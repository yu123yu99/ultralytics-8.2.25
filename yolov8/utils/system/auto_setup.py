#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
自动设置和初始化模块
实现"呆瓜式"操作：自动创建目录、自动下载模型、自动检查依赖等
"""

import logging
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Optional, Union

from packaging.requirements import InvalidRequirement, Requirement
import yaml

from yolov8.utils.common.runtime_paths import get_project_root, resolve_configured_path
from yolov8.utils.inference_config import DEFAULT_MODEL_PATH
from yolov8.utils.system.dependency_requirements import inspect_requirement, load_requirements


DEFAULT_REQUIREMENTS_FILE = Path(__file__).resolve().parents[2] / "requirements.txt"


def _load_yolo_class():
    """Import the heavyweight model runtime only when a download is requested."""
    from ultralytics import YOLO

    return YOLO


class AutoSetup:
    """自动设置类 - 实现完全自动化初始化"""

    def __init__(self, config_manager=None, logger=None, *, project_root: str | Path | None = None):
        """
        初始化自动设置

        Args:
            config_manager: 配置管理器实例
            logger: 日志记录器
        """
        self.config = config_manager
        self.logger = logger or self._get_default_logger()
        root = get_project_root(project_root)
        configured_root = self._config_get("paths.root", "")
        self.base_dir = (
            resolve_configured_path(configured_root, config=self.config, project_root=root).resolve()
            if configured_root
            else root
        )

        # ✅ 新增：自动设置统计
        self._total_setups = 0
        self._config_files_created = 0
        self._directories_created = 0
        self._models_downloaded = 0
        self._dependencies_checked = 0

    def _config_get(self, key: str, default: Any = None) -> Any:
        if self.config is None:
            return default
        getter = getattr(self.config, "get", None)
        if not callable(getter):
            return default
        try:
            return getter(key, default)
        except TypeError:
            return getter(key, default=default)

    def _resolve_path(self, path_like: str | Path) -> Path:
        return resolve_configured_path(path_like, config=self.config, project_root=self.base_dir).resolve()

    def _get_default_logger(self):
        """获取默认日志记录器"""
        logger = logging.getLogger(__name__)
        if not logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
        return logger

    def ensure_config_file(self, config_path: str | Path | None = None) -> bool:
        """Ensure the selected configuration file exists using the unified schema defaults."""
        selected_path = config_path or getattr(self.config, "_config_file", None)
        if not selected_path:
            selected_path = self._config_get("auto_setup.config_file", "config.yaml")
        config_file = self._resolve_path(selected_path)
        if config_file.is_file():
            self.logger.debug(f"配置文件已存在: {config_file}")
            return True

        self.logger.info(f"配置文件不存在，正在创建统一默认配置: {config_file}")
        try:
            from yolov8.utils.common.env_config import ConfigManager

            generated = ConfigManager(config_file).data
            if not isinstance(generated, dict) or not generated:
                raise ValueError("统一配置层未返回有效默认配置")
            config_file.parent.mkdir(parents=True, exist_ok=True)
            config_file.write_text(
                yaml.safe_dump(generated, allow_unicode=True, sort_keys=False),
                encoding="utf-8",
            )
            self.logger.info(f"✓ 默认配置文件已创建: {config_file}")
            self._config_files_created += 1
            return True
        except Exception as exc:
            self.logger.error(f"创建配置文件失败: {exc}")
            return False

    def ensure_directories(self, dirs: Optional[List[str]] = None) -> Dict[str, bool]:
        """
        确保所有必要的目录存在，如果不存在则自动创建

        Args:
            dirs: 要创建的目录列表，如果为None则创建所有必要目录

        Returns:
            创建结果字典
        """
        if dirs is None:
            configured_dirs = self._config_get("auto_setup.directories", [])
            if not isinstance(configured_dirs, (list, tuple)):
                self.logger.error("auto_setup.directories 必须是路径列表")
                return {"auto_setup.directories": False}
            dirs = [str(value).strip() for value in configured_dirs if str(value).strip()]

        results: Dict[str, bool] = {}
        for dir_path in dirs:
            try:
                dir_obj = self._resolve_path(dir_path)
                if dir_obj.exists() and not dir_obj.is_dir():
                    raise NotADirectoryError(f"目标路径不是目录: {dir_obj}")
                if not dir_obj.exists():
                    dir_obj.mkdir(parents=True, exist_ok=True)
                    self._directories_created += 1
                results[dir_path] = True
                self.logger.debug(f"✓ 目录已确保存在: {dir_path}")
            except Exception as e:
                results[dir_path] = False
                self.logger.warning(f"创建目录失败: {dir_path}, 错误: {e}")

        return results

    def ensure_model_file(self, model_path: Union[str, Path], auto_download: bool = True) -> bool:
        """
        确保模型文件存在，如果不存在则自动下载

        Args:
            model_path: 模型文件路径
            auto_download: 是否自动下载

        Returns:
            是否成功
        """
        model_file = Path(model_path)

        if not model_file.is_absolute():
            model_file = self._resolve_path(model_file)

        if model_file.is_file():
            self.logger.debug(f"模型文件已存在: {model_path}")
            return True
        if model_file.exists():
            self.logger.error(f"模型路径不是文件: {model_file}")
            return False

        if not auto_download:
            self.logger.warning(f"模型文件不存在: {model_path}，且未启用自动下载")
            return False

        try:
            yolo_class = _load_yolo_class()
        except ImportError:
            self.logger.error("ultralytics未安装，无法自动下载模型")
            return False

        # 提取模型名称（如 yolov8n.pt）
        model_name = model_file.name

        self.logger.info(f"模型文件不存在，正在自动下载: {model_name}")

        try:
            model_file.parent.mkdir(parents=True, exist_ok=True)
            yolo_class(str(model_file))
            if model_file.is_file():
                self.logger.info(f"✓ 模型下载成功: {model_path}")
                self._models_downloaded += 1
                return True
            else:
                # 可能下载到了其他位置，尝试查找
                possible_locations = [
                    self.base_dir / model_name,
                    Path.home() / ".ultralytics" / "weights" / model_name,
                ]
                for loc in possible_locations:
                    if loc.exists():
                        self.logger.info(f"✓ 模型已下载到: {loc}")
                        # 复制到目标位置
                        import shutil

                        model_file.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(loc, model_file)
                        self._models_downloaded += 1
                        return True

                self.logger.warning(f"模型下载可能失败，请手动检查: {model_name}")
                return False
        except Exception as e:
            self.logger.error(f"自动下载模型失败: {e}")
            return False

    def ensure_dataset_config(self, config_path: str | Path | None = None) -> bool:
        """Validate the selected dataset configuration without creating placeholder data."""
        selected_path = config_path
        if not selected_path:
            try:
                from yolov8.utils.dataset_registry import resolve_active_dataset_config

                selected_path = resolve_active_dataset_config(config=self.config)
            except Exception as exc:
                self.logger.debug(f"读取活动数据集失败: {exc}", exc_info=True)
            selected_path = (
                selected_path
                or self._config_get("training.data_config", "")
                or self._config_get("paths.data_config", "")
                or self._config_get("dataset.config", "")
            )

        if not selected_path:
            self.logger.info("尚未选择数据集，跳过数据集配置检查")
            return False

        config_file = self._resolve_path(selected_path)
        if config_file.is_file():
            self.logger.debug(f"数据集配置文件已存在: {config_file}")
            return True

        self.logger.error(
            f"数据集配置文件不存在: {config_file}。请注册有效数据集；自动设置不会创建无样本的占位配置。"
        )
        return False

    def _requirements_file(self) -> Path:
        configured = self._config_get("auto_setup.requirements_file", "")
        return self._resolve_path(configured) if configured else DEFAULT_REQUIREMENTS_FILE.resolve()

    def _install_requirements(self, requirements: List[str]) -> bool:
        if not requirements:
            return True
        timeout_sec = max(1.0, float(self._config_get("auto_setup.install_timeout_sec", 1800.0)))
        command = [sys.executable, "-m", "pip", "install", *requirements]
        try:
            subprocess.run(  # noqa: S603 - active Python and parsed requirements
                command, check=True, timeout=timeout_sec
            )
            return True
        except (OSError, subprocess.SubprocessError) as exc:
            self.logger.error(f"依赖安装失败: {exc}")
            return False

    def check_dependencies(self, auto_install: bool = False) -> Dict[str, bool]:
        """Validate every active requirement declared by the canonical manifest."""
        requirements_file = self._requirements_file()
        try:
            requirements = load_requirements(requirements_file)
        except (FileNotFoundError, ValueError) as exc:
            self.logger.error(f"无法读取依赖清单: {exc}")
            return {"requirements_file": False}

        results: Dict[str, bool] = {}
        unsatisfied: List[str] = []
        for requirement in requirements:
            status = inspect_requirement(requirement)
            results[requirement.name] = status.is_satisfied
            if status.is_satisfied:
                self.logger.debug(
                    f"✓ 依赖正常: {requirement.name} {status.installed_version}"
                )
                continue
            unsatisfied.append(str(requirement))
            self.logger.warning(f"依赖未满足: {requirement} ({status.issue})")

        if unsatisfied:
            self.logger.warning(f"依赖清单: {requirements_file}")
            for requirement in unsatisfied:
                self.logger.warning(f"  {sys.executable} -m pip install {requirement}")

        if unsatisfied and auto_install:
            self.logger.info("正在安装未满足的项目依赖...")
            if self._install_requirements(unsatisfied):
                self.logger.info("✓ 项目依赖安装完成，正在重新验证")
                return self.check_dependencies(auto_install=False)

        return results

    def check_optional_dependencies(
        self,
        check_gui: bool = False,
        check_edge: bool = False,
        auto_install_gui: bool = False,
        auto_install_edge: bool = False,
    ) -> Dict[str, Dict[str, bool]]:
        """Validate configured optional dependency groups."""
        results: Dict[str, Dict[str, bool]] = {"gui": {}, "edge": {}}
        install_requirements: List[str] = []

        groups = (
            ("gui", check_gui, auto_install_gui),
            ("edge", check_edge, auto_install_edge),
        )
        for group, should_check, should_install in groups:
            if not should_check:
                continue
            entries = self._config_get(f"auto_setup.optional_dependencies.{group}", [])
            if not isinstance(entries, (list, tuple)):
                self.logger.error(f"auto_setup.optional_dependencies.{group} 必须是列表")
                results[group]["configuration"] = False
                continue

            for index, entry in enumerate(entries):
                if isinstance(entry, str):
                    requirement_text = entry
                    import_name = None
                    allow_auto_install = True
                elif isinstance(entry, dict):
                    requirement_text = str(entry.get("requirement", "")).strip()
                    import_name = str(entry.get("import_name", "")).strip() or None
                    allow_auto_install = bool(entry.get("auto_install", True))
                else:
                    results[group][f"configuration[{index}]"] = False
                    self.logger.error(f"可选依赖配置项格式无效: {group}[{index}]")
                    continue

                try:
                    requirement = Requirement(requirement_text)
                except InvalidRequirement as exc:
                    results[group][f"configuration[{index}]"] = False
                    self.logger.error(f"可选依赖配置无效: {requirement_text!r} ({exc})")
                    continue
                if requirement.marker is not None and not requirement.marker.evaluate():
                    continue

                status = inspect_requirement(requirement, import_name=import_name)
                result_key = status.import_name
                results[group][result_key] = status.is_satisfied
                if status.is_satisfied:
                    self.logger.debug(
                        f"✓ 可选依赖正常: {requirement.name} {status.installed_version}"
                    )
                    continue

                self.logger.warning(f"可选依赖未满足: {requirement} ({status.issue})")
                if should_install and allow_auto_install:
                    install_requirements.append(str(requirement))
                else:
                    self.logger.info(f"  手动安装或配置: {requirement}")

        if install_requirements:
            self.logger.info("正在安装已授权的可选依赖...")
            if self._install_requirements(install_requirements):
                self.logger.info("✓ 可选依赖安装完成，正在重新验证")
                return self.check_optional_dependencies(
                    check_gui=check_gui,
                    check_edge=check_edge,
                    auto_install_gui=False,
                    auto_install_edge=False,
                )

        return results

    def full_setup(self, auto_download_models: bool = True, auto_install_deps: bool = False) -> bool:
        """
        完整自动设置：创建所有必要的目录、配置文件、下载模型等

        Args:
            auto_download_models: 是否自动下载模型
            auto_install_deps: 是否自动安装依赖

        Returns:
            是否成功
        """
        self.logger.info("=" * 60)
        self.logger.info("开始自动设置...")
        self.logger.info("=" * 60)
        success = True

        # 1. 检查核心依赖
        self.logger.info("检查核心依赖...")
        deps = self.check_dependencies(auto_install=auto_install_deps)
        self._dependencies_checked += 1
        if not all(deps.values()):
            success = False
            missing = [k for k, v in deps.items() if not v]
            self.logger.warning(f"部分项目依赖未满足: {missing}")
            if not auto_install_deps:
                self.logger.info(f"提示: 运行 '{sys.executable} -m pip install -r {self._requirements_file()}'")

        # 1.1 可选依赖检查（GUI / 边缘加速）
        gui_optional = bool(self._config_get("auto_setup.check_optional_deps", False))
        edge_optional = bool(self._config_get("auto_setup.check_edge_optional_deps", False))
        auto_install_gui = bool(self._config_get("auto_setup.auto_install_gui_deps", False))
        auto_install_edge = bool(self._config_get("auto_setup.auto_install_edge_deps", False))

        if gui_optional or edge_optional:
            self.check_optional_dependencies(
                check_gui=gui_optional,
                check_edge=edge_optional,
                auto_install_gui=auto_install_gui,
                auto_install_edge=auto_install_edge,
            )

        # 2. 创建配置文件
        self.logger.info("检查配置文件...")
        success = self.ensure_config_file() and success

        # 3. 创建目录。数据集由注册中心管理，不在环境初始化时伪造。
        self.logger.info("创建必要目录...")
        dir_results = self.ensure_directories()
        failed_dirs = [k for k, v in dir_results.items() if not v]
        if failed_dirs:
            success = False
            self.logger.warning(f"部分目录创建失败: {failed_dirs}")

        # 4. 下载模型（如果需要）
        if auto_download_models and self.config:
            self.logger.info("检查模型文件...")
            model_paths = [
                self._config_get("model.paths.train", self._config_get("model.path", DEFAULT_MODEL_PATH)),
                self._config_get("model.paths.predict", self._config_get("model.path", DEFAULT_MODEL_PATH)),
                self._config_get("model.paths.webcam", self._config_get("model.path", DEFAULT_MODEL_PATH)),
            ]
            for model_path in set(model_paths):  # 去重
                if model_path and not self.ensure_model_file(model_path, auto_download=True):
                    success = False

        # ✅ 新增：更新统计
        self._total_setups += 1

        self.logger.info("=" * 60)
        self.logger.info("自动设置完成！" if success else "自动设置完成，但存在未解决问题")
        self.logger.info("=" * 60)

        return success

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取自动设置统计信息（增强版：新增功能）

        Returns:
            统计字典
        """
        stats = {
            "total_setups": self._total_setups,
            "config_files_created": self._config_files_created,
            "directories_created": self._directories_created,
            "models_downloaded": self._models_downloaded,
            "dependencies_checked": self._dependencies_checked,
        }
        return stats

    def __enter__(self):
        """上下文管理器入口（增强版：新增功能）"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口（增强版：新增功能）"""
        if self.logger:
            self.logger.info("自动设置退出。")
        return False

    def reset_statistics(self):
        """重置统计信息（增强版：新增功能）"""
        self._total_setups = 0
        self._config_files_created = 0
        self._directories_created = 0
        self._models_downloaded = 0
        self._dependencies_checked = 0
        self.logger.info("自动设置统计信息已重置。")


def auto_setup(config_manager=None, logger=None, **kwargs) -> bool:
    """
    自动设置快捷函数

    Args:
        config_manager: 配置管理器
        logger: 日志记录器
        **kwargs: 传递给full_setup的参数

    Returns:
        是否成功
    """
    setup = AutoSetup(config_manager, logger)
    return setup.full_setup(**kwargs)
