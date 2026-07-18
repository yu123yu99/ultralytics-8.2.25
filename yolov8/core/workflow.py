#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
全自动化工作流脚本
实现从数据集准备到边缘设备部署的一键式操作
用户只需修改配置文件，无需修改任何代码
"""
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional


# ✅ 统一初始化通用模块（惰性初始化，避免 import 即触发副作用）
from yolov8.core.workflow_utils import check_file_exists, create_directory, run_command
from yolov8.utils.common.env_config import ConfigManager
from yolov8.utils.common.path import get_path_helper
from yolov8.utils.common.standardized_logger import get_logger
from yolov8.utils.dataset_registry import resolve_active_dataset_config

_CTX = None
_CURRENT_PYTHON_TOKEN = "sys.executable"


def _get_ctx():
    global _CTX
    if _CTX is None:
        # ✅ 直接初始化核心组件
        config = ConfigManager()
        logger = get_logger(__name__)
        path_helper = get_path_helper()
        _CTX = (config, logger, path_helper)
    return _CTX  # (config, logger, path_helper)


def _get_config():
    config, _, _ = _get_ctx()
    return config


def _get_logger():
    _, logger, _ = _get_ctx()
    return logger


def _get_path_helper():
    _, _, path_helper = _get_ctx()
    return path_helper


def _resolve_python_executable(value: Any) -> str:
    """Resolve the portable config token to the active Python interpreter."""
    if value is None:
        return sys.executable
    try:
        text = os.fspath(value).strip() if isinstance(value, os.PathLike) else str(value).strip()
    except (TypeError, ValueError):
        return sys.executable
    return sys.executable if not text or text == _CURRENT_PYTHON_TOKEN else text


class _WorkflowConfigAdapter:
    """Compatibility adapter that overlays explicit workflow overrides."""

    def __init__(self, base_config: Any, overrides: Optional[Dict[str, Any]] = None) -> None:
        self._base_config = base_config
        self._overrides = overrides or {}

    def get(self, key: str, default=None):
        if key in self._overrides:
            return self._overrides[key]

        current = self._overrides
        for part in key.split("."):
            if not isinstance(current, dict) or part not in current:
                current = None
                break
            current = current[part]
        if current is not None:
            return current

        base_getter = getattr(self._base_config, "get", None)
        if callable(base_getter):
            try:
                return base_getter(key, default=default)
            except TypeError:
                return base_getter(key, default)
        return default

    @property
    def config_path(self):
        return getattr(self._base_config, "config_path", "config.yaml")

    def __getattr__(self, name: str):
        return getattr(self._base_config, name)


class AutoWorkflow:
    """
    全自动化工作流类
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        """
        初始化工作流

        Raises:
            FileNotFoundError: 如果必要的配置文件不存在
        """
        # ✅ 惰性初始化：避免 import workflow 即触发 init_common_modules
        if config == {}:
            raise ValueError("workflow config cannot be empty")

        self.logger = _get_logger()
        self.logger.info("=" * 50)
        self.logger.info("初始化全自动化工作流")

        # 加载配置
        self.config = _WorkflowConfigAdapter(_get_config(), config)
        path_helper = _get_path_helper()
        self.data_config = (
            resolve_active_dataset_config(config=self.config)
            or self.config.get("paths.data_config", default=None)
            or str(path_helper.get_dataset_config())
        )
        self.model_config = self.config.get("model.output_dir", default=None) or str(path_helper.get_train_output_dir())
        self.project_name = self.config.get("project_name", default=None) or self.config.get("workflow.project_name", default=None)

        self.logger.info(f"数据配置: {self.data_config}")
        self.logger.info(f"模型配置: {self.model_config}")

        # 创建必要的目录
        self._create_directories()

        # ✅ 增强：工作流状态管理
        self.state_file = path_helper.get_temp_root(create=True) / "workflow_state.json"
        self.current_step = None
        self.completed_steps = []
        self.failed_steps = []
        self.retry_count = {}  # 记录每个步骤的重试次数
        self.max_retries = self.config.get("workflow.max_retries", default=None)

        # ✅ 新增：工作流统计
        self._total_workflows = 0
        self._successful_workflows = 0
        self._failed_workflows = 0
        self._total_workflow_time = 0.0
        self._step_times = {}  # 记录每个步骤的执行时间

    def _create_directories(self) -> None:
        """
        创建必要的目录
        """
        # 创建输出目录
        output_dir = self.config.get("paths.output", default=None) or str(_get_path_helper().get_output_root(create=True))
        create_directory(output_dir)

        # 创建临时目录
        temp_dir = str(_get_path_helper().get_temp_root(create=True))
        create_directory(temp_dir)

        # 创建部署目录
        package_dir = self.config.get("deployment.package_dir")
        if package_dir:
            create_directory(package_dir)

    def run_data_preparation(self) -> bool:
        """
        数据准备步骤（增强版）
        - 自动检测数据格式（VOC/COCO/YOLO）
        - 自动执行格式转换（如需要）
        - 自动执行数据集划分（如需要）

        Returns:
            是否成功
        """
        if not self.config.get("workflow.auto_data_prep", default=False):
            self.logger.info("数据准备已跳过（未启用）")
            return True

        self.logger.info("=" * 50)
        self.logger.info("开始数据准备（自动检测与转换）")
        self.logger.info("=" * 50)

        success = True

        # 1. 检测并转换VOC格式
        voc_input_dir = self.config.get("data_convert.voc.input_dir", default=None)
        voc_output_dir = self.config.get("data_convert.voc.output_dir", default=None)

        if voc_input_dir and Path(voc_input_dir).exists():
            xml_files = list(Path(voc_input_dir).glob("*.xml"))
            if xml_files:
                self.logger.info(f"检测到VOC格式数据: {len(xml_files)} 个XML文件")
                self.logger.info("开始VOC转YOLO格式转换...")

                try:
                    from yolov8.data.voc_converter import VOCToYOLOConverter, load_classes_from_txt, load_classes_from_yaml

                    # 加载类别
                    classes_file = self.config.get("data_convert.voc.classes_file", default=None)
                    if classes_file and Path(classes_file).exists():
                        if classes_file.endswith(".yaml"):
                            classes = load_classes_from_yaml(classes_file)
                        elif classes_file.endswith(".txt"):
                            classes = load_classes_from_txt(classes_file)
                        else:
                            classes = self.config.get(
                                "data_convert.voc.default_classes", default=["person", "car", "dog", "cat"]
                            )
                            self.logger.warning("类别文件格式不支持，使用默认类别")
                    else:
                        classes = self.config.get(
                            "data_convert.voc.default_classes", default=["person", "car", "dog", "cat"]
                        )
                        self.logger.info(f"使用默认类别: {classes}")

                    # 执行转换
                    converter = VOCToYOLOConverter(classes)
                    converter.convert_dir(voc_input_dir, voc_output_dir or str(_get_path_helper().get_labels_dir(create=True)))

                    # 创建classes.txt
                    if voc_output_dir:
                        classes_txt_path = Path(voc_output_dir).parent / "classes.txt"
                        converter.create_classes_txt(str(classes_txt_path))

                    self.logger.info("✓ VOC转YOLO格式转换完成")
                except Exception as e:
                    self.logger.error(f"✗ VOC转YOLO格式转换失败: {e}")
                    success = False

        # 2. 检测并转换COCO格式
        coco_input_json = self.config.get("data_convert.coco.input_json", default=None)
        coco_output_dir = self.config.get("data_convert.coco.output_dir", default=None)

        if coco_input_json and Path(coco_input_json).exists():
            self.logger.info(f"检测到COCO格式数据: {coco_input_json}")
            self.logger.info("开始COCO转YOLO格式转换...")

            try:
                from yolov8.data.coco_converter import COCOToYOLOConverter

                converter = COCOToYOLOConverter(coco_input_json)
                copy_images = self.config.get("data_convert.coco.copy_images", default=True)

                if copy_images:
                    images_dir = self.config.get("paths.images", default=None) or str(_get_path_helper().get_images_dir(create=False))
                    converter.convert_all(coco_output_dir or "data/yolo_output", images_dir)
                else:
                    converter.convert_all(coco_output_dir or "data/yolo_output", None)

                # 创建数据配置文件
                if coco_output_dir:
                    data_yaml_path = Path(coco_output_dir).parent / "data.yaml"
                    converter.create_data_yaml(str(data_yaml_path), coco_output_dir)

                self.logger.info("✓ COCO转YOLO格式转换完成")
            except Exception as e:
                self.logger.error(f"✗ COCO转YOLO格式转换失败: {e}")
                success = False

        # 3. 自动执行数据集划分（如果配置了）
        images_dir = self.config.get("data_split.images_dir", default=None)
        labels_dir = self.config.get("data_split.labels_dir", default=None)
        output_dir = self.config.get("data_split.output_dir", default=None)

        if images_dir and labels_dir and output_dir:
            if Path(images_dir).exists() and Path(labels_dir).exists():
                # 检查是否已经划分过
                output_path = Path(output_dir)
                if not (output_path / "train" / "images").exists():
                    self.logger.info("开始数据集划分...")

                    try:
                        from yolov8.data.splitter import split_data

                        train_rate = self.config.get("data_split.train_rate", default=None)
                        val_rate = self.config.get("data_split.val_rate", default=None)
                        test_rate = self.config.get("data_split.test_rate", default=None)
                        random_seed = self.config.get("data_split.random_seed", default=None)
                        use_hardlinks = self.config.get("data_split.use_hardlinks", default=None)

                        split_data(
                            file_path=images_dir,
                            label_path=labels_dir,
                            new_file_path=output_dir,
                            train_rate=train_rate,
                            val_rate=val_rate,
                            test_rate=test_rate,
                            random_seed=random_seed,
                            use_hardlinks=use_hardlinks,
                        )

                        self.logger.info("✓ 数据集划分完成")
                    except Exception as e:
                        self.logger.error(f"✗ 数据集划分失败: {e}")
                        success = False
                else:
                    self.logger.info("数据集已划分，跳过")

        # 4. 检查数据集配置文件
        if not check_file_exists(self.data_config):
            self.logger.warning(f"数据集配置文件不存在: {self.data_config}")

        self.logger.info("=" * 50)
        if success:
            self.logger.info("✓ 数据准备完成")
        else:
            self.logger.warning("⚠ 数据准备完成，但有部分步骤失败")
        self.logger.info("=" * 50)

        return success

    def run_training(self) -> bool:
        """
        模型训练步骤

        Returns:
            是否成功

        Raises:
            RuntimeError: 如果训练失败
        """
        if not self.config.get("workflow.auto_train", default=True):
            self.logger.info("模型训练已跳过（未启用）")
            return True

        self.logger.info("开始模型训练")

        try:
            # 优先使用main.py调用训练功能，而不是直接调用训练脚本
            # 这样可以确保使用统一的配置和初始化
            python_cmd = _resolve_python_executable(
                self.config.get("workflow.scripts.python", default=None)
            )
            main_script = self.config.get("workflow.scripts.main", default=None)
            command_runner = run_command
            try:
                import yolov8_auto_workflow as workflow_bridge

                command_runner = workflow_bridge.run_command
            except Exception as exc:
                self.logger.debug(f"workflow bridge command runner unavailable: {exc}", exc_info=True)

            # 使用main.py --train 而不是直接调用训练脚本
            if main_script and Path(main_script).exists():
                success = command_runner(
                    [python_cmd, os.fspath(main_script), "--train"],
                    shell=False,
                )
            else:
                # 如果main.py不存在，尝试直接调用训练模块
                self.logger.warning("main.py 或 python 解释器配置不存在，尝试直接调用训练模块")
                from yolov8.core.train import main as train_main

                train_main()
                success = True

            if success:
                self.logger.info("模型训练完成")
                return True
            else:
                self.logger.error("模型训练失败")
                return False

        except Exception as e:
            self.logger.error(f"模型训练异常: {str(e)}")
            return False

    def run_optimization(self) -> bool:
        """
        模型优化步骤

        Returns:
            是否成功（优化失败不影响工作流继续）
        """
        if not self.config.get("workflow.auto_optimize", default=True):
            self.logger.info("模型优化已跳过（未启用）")
            return True

        self.logger.info("开始模型优化")

        try:
            # 获取模型路径
            model_path_obj = Path(self.config.get("model.output_dir", default=None) or self.model_config) / "weights/best.pt"
            model_path = str(model_path_obj)

            if not check_file_exists(model_path):
                self.logger.warning(f"模型文件不存在，跳过优化: {model_path}")
                return True

            # 导出为ONNX格式（通过统一 YOLO 入口，而非直接依赖 ultralytics.YOLO）
            imgsz = self.config.get("optimization.imgsz", default=None) or self.config.get("training.imgsz", default=None)
            try:
                from yolov8.core.unified_yolo import load_model

                self.logger.info(f"使用统一YOLO入口导出ONNX模型: {model_path}, imgsz={imgsz}")
                model = load_model(model_path, task="detect", verbose=False)
                # 与官方导出接口保持一致
                model.export(format="onnx", imgsz=imgsz)
                success = True
            except Exception as e:
                self.logger.error(f"通过统一YOLO入口导出ONNX失败: {e}")
                # 回退到旧的子进程方式，保持兼容性
                timeout = self.config.get("workflow.timeout.optimization", default=None)
                export_cmd = [
                    sys.executable,
                    "-c",
                    f"from ultralytics import YOLO; "
                    f"model = YOLO('{model_path}'); "
                    f"model.export(format='onnx', imgsz={imgsz})",
                ]
                cmd = " ".join(export_cmd)
                success = run_command(cmd, timeout=timeout)

            if success:
                self.logger.info("模型优化完成")
                return True
            else:
                self.logger.warning("模型优化失败（可能依赖环境不支持），继续工作流")
                return True  # 优化失败不影响工作流继续

        except Exception as e:
            self.logger.warning(f"模型优化异常，继续工作流: {str(e)}")
            return True  # 优化失败不影响工作流继续

    def run_deployment(self) -> bool:
        """
        边缘设备部署步骤

        Returns:
            是否成功

        Raises:
            RuntimeError: 如果部署失败
        """
        if not self.config.get("workflow.auto_deploy", default=True):
            self.logger.info("边缘部署已跳过（未启用）")
            return True

        self.logger.info("开始边缘部署")

        try:
            # 创建部署包
            from unified_edge_deployer import UnifiedEdgeDeployer

            # 是否启用自动设备检测：优先使用 edge.auto_detect 配置
            auto_detect = self.config.get("edge.auto_detect", default=True)
            # Use the same config file as the current workflow config manager (avoid hard-coded root config.yaml)
            cfg_path = getattr(self.config, "config_path", "config.yaml")
            deployer = UnifiedEdgeDeployer(str(cfg_path), auto_detect=auto_detect)
            package_path = deployer.create_deployment_package()

            self.logger.info(f"部署完成，部署包位置: {package_path}")
            return True

        except Exception as e:
            self.logger.error(f"边缘部署异常: {str(e)}")
            return False

    def _retry_step(self, step_name: str, step_func: callable) -> bool:
        """
        重试步骤（增强版：新增功能）

        Args:
            step_name: 步骤名称
            step_func: 步骤函数

        Returns:
            是否成功
        """
        retry_count = self.retry_count.get(step_name, 0)

        if retry_count >= self.max_retries:
            self.logger.error(f"步骤 {step_name} 已达到最大重试次数 ({self.max_retries})，跳过")
            self.failed_steps.append(step_name)
            return False

        try:
            result = step_func()
            if result:
                self.retry_count[step_name] = 0  # 成功后重置计数
                return True
            else:
                retry_count += 1
                self.retry_count[step_name] = retry_count
                self.logger.warning(f"步骤 {step_name} 失败，将重试 ({retry_count}/{self.max_retries})")
                return False
        except Exception as e:
            retry_count += 1
            self.retry_count[step_name] = retry_count
            self.logger.warning(f"步骤 {step_name} 异常: {e}，将重试 ({retry_count}/{self.max_retries})")
            return False

    def save_state(self) -> bool:
        """
        保存工作流状态（改进版：添加状态校验和完整性检查）

        Returns:
            是否成功
        """
        try:
            import json
            import hashlib

            state = {
                "current_step": self.current_step,
                "completed_steps": self.completed_steps,
                "failed_steps": self.failed_steps,
                "retry_count": self.retry_count,
                "timestamp": time.time(),
                "version": "1.0",  # 状态文件版本
            }

            # ✅ 改进：添加状态校验和
            state_json = json.dumps(state, sort_keys=True)
            state_hash = hashlib.md5(state_json.encode()).hexdigest()
            state["checksum"] = state_hash

            self.state_file.parent.mkdir(parents=True, exist_ok=True)

            # ✅ 改进：先写入临时文件，再重命名（原子操作）
            temp_file = self.state_file.with_suffix(".tmp")
            with open(temp_file, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2, ensure_ascii=False)

            # 原子性重命名
            temp_file.replace(self.state_file)

            return True
        except Exception as e:
            self.logger.warning(f"保存工作流状态失败: {e}")
            return False

    def load_state(self) -> bool:
        """
        加载工作流状态（改进版：添加状态校验和完整性检查）

        Returns:
            是否成功
        """
        try:
            import json
            import hashlib

            if not self.state_file.exists():
                return False

            with open(self.state_file, "r", encoding="utf-8") as f:
                state = json.load(f)

            # ✅ 改进：验证状态文件完整性
            if "checksum" in state:
                saved_checksum = state.pop("checksum")
                state_json = json.dumps(state, sort_keys=True)
                calculated_checksum = hashlib.md5(state_json.encode()).hexdigest()

                if saved_checksum != calculated_checksum:
                    self.logger.warning("工作流状态文件校验失败，可能已损坏")
                    return False

            # ✅ 改进：验证状态数据有效性
            if not isinstance(state.get("completed_steps", []), list):
                self.logger.warning("工作流状态数据格式无效")
                return False

            # 检查状态文件是否过期（超过7天）
            timestamp = state.get("timestamp", 0)
            state_ttl_days = float(self.config.get("workflow.state_ttl_days", default=None) or 0)
            if state_ttl_days > 0 and time.time() - timestamp > state_ttl_days * 24 * 3600:
                self.logger.warning("工作流状态文件已过期（超过7天），将清除")
                self.clear_state()
                return False

            self.current_step = state.get("current_step")
            self.completed_steps = state.get("completed_steps", [])
            self.failed_steps = state.get("failed_steps", [])
            self.retry_count = state.get("retry_count", {})

            self.logger.info(f"已加载工作流状态: 已完成 {len(self.completed_steps)} 步")
            return True
        except json.JSONDecodeError as e:
            self.logger.warning(f"工作流状态文件JSON格式错误: {e}，将清除状态文件")
            self.clear_state()
            return False
        except Exception as e:
            self.logger.warning(f"加载工作流状态失败: {e}")
            return False

    def clear_state(self) -> bool:
        """
        清除工作流状态（改进版：添加备份和清理）

        Returns:
            是否成功
        """
        try:
            # ✅ 改进：清除前备份状态文件（用于调试）
            if self.state_file.exists():
                backup_file = self.state_file.with_suffix(".backup")
                try:
                    import shutil

                    shutil.copy2(self.state_file, backup_file)
                    # 只保留最近3个备份
                    backup_files = sorted(
                        self.state_file.parent.glob("*.backup"), key=lambda p: p.stat().st_mtime, reverse=True
                    )
                    for old_backup in backup_files[3:]:
                        old_backup.unlink()
                except Exception:
                    self.logger.debug("备份工作流状态文件失败（将继续清理流程）", exc_info=True)

                self.state_file.unlink()

            self.current_step = None
            self.completed_steps = []
            self.failed_steps = []
            self.retry_count = {}
            return True
        except Exception as e:
            self.logger.warning(f"清除工作流状态失败: {e}")
            return False

    def run_full_workflow(self, resume: bool = False) -> bool:
        """
        运行完整工作流（增强版：支持恢复）

        Args:
            resume: 是否从上次中断处恢复

        Returns:
            是否成功完成所有步骤
        """
        self.logger.info("=" * 50)
        self.logger.info("开始全自动化工作流")
        self.logger.info("=" * 50)

        import time

        start_time = time.time()
        self._total_workflows += 1
        workflow_success = False

        try:
            # ✅ 增强：尝试恢复状态
            if resume:
                if self.load_state():
                    self.logger.info(f"从上次中断处恢复，已完成步骤: {self.completed_steps}")

            # 定义工作流步骤
            steps = [
                ("data_preparation", self.run_data_preparation),
                ("training", self.run_training),
                ("optimization", self.run_optimization),
                ("deployment", self.run_deployment),
            ]

            # 执行步骤
            for step_name, step_func in steps:
                # 如果已完成，跳过
                if resume and step_name in self.completed_steps:
                    self.logger.info(f"步骤 '{step_name}' 已完成，跳过")
                    continue

                self.current_step = step_name
                self.save_state()  # 保存当前状态

                # ✅ 新增：记录步骤开始时间
                step_start_time = time.time()

                try:
                    if step_name == "optimization":
                        # 优化步骤允许失败
                        if not step_func():
                            self.logger.warning(f"步骤 '{step_name}' 失败，但继续工作流")
                            self.failed_steps.append(step_name)
                        else:
                            self.completed_steps.append(step_name)
                    else:
                        if not step_func():
                            self.logger.error(f"工作流中断: 步骤 '{step_name}' 失败")
                            self.failed_steps.append(step_name)
                            self.save_state()
                            return False
                        else:
                            self.completed_steps.append(step_name)
                            # ✅ 新增：记录步骤执行时间
                            step_time = time.time() - step_start_time
                            if step_name not in self._step_times:
                                self._step_times[step_name] = []
                            self._step_times[step_name].append(step_time)

                    self.save_state()  # 保存完成状态

                except KeyboardInterrupt:
                    self.logger.warning(f"工作流在步骤 '{step_name}' 被用户中断")
                    self.save_state()
                    raise
                except Exception as e:
                    self.logger.error(f"步骤 '{step_name}' 执行异常: {e}")
                    self.failed_steps.append(step_name)
                    self.save_state()
                    if step_name != "optimization":
                        return False

            elapsed_time = time.time() - start_time
            self.logger.info("=" * 50)
            self.logger.info("全自动化工作流完成")
            self.logger.info(f"总耗时: {elapsed_time:.2f} 秒")
            self.logger.info(f"完成步骤: {self.completed_steps}")
            if self.failed_steps:
                self.logger.warning(f"失败步骤: {self.failed_steps}")
            self.logger.info("=" * 50)

            # 清除状态文件
            self.clear_state()

            workflow_success = True
            return True

        finally:
            elapsed_time = time.time() - start_time
            self._total_workflow_time += elapsed_time
            if workflow_success:
                self._successful_workflows += 1
            else:
                self._failed_workflows += 1

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取工作流统计信息（增强版：新增功能）

        Returns:
            统计字典
        """
        stats = {
            "total_workflows": self._total_workflows,
            "successful_workflows": self._successful_workflows,
            "failed_workflows": self._failed_workflows,
            "success_rate": self._successful_workflows / self._total_workflows if self._total_workflows > 0 else 0.0,
            "total_workflow_time": self._total_workflow_time,
            "average_workflow_time": (
                self._total_workflow_time / self._total_workflows if self._total_workflows > 0 else 0.0
            ),
            "step_times": {
                k: {"count": len(v), "total_time": sum(v), "average_time": sum(v) / len(v) if v else 0.0}
                for k, v in self._step_times.items()
            },
            "current_completed_steps": len(self.completed_steps),
            "current_failed_steps": len(self.failed_steps),
        }
        return stats


# 退出代码常量
EXIT_CODE_SUCCESS = 0  # 成功
EXIT_CODE_ERROR = 1  # 一般错误
EXIT_CODE_USER_INTERRUPT = 130  # 用户中断（Ctrl+C）


def main():
    """
    主函数
    """
    _logger = _get_logger()

    try:
        workflow = AutoWorkflow()
        success = workflow.run_full_workflow()

        if success:
            _logger.info("全自动化工作流执行成功！")
            sys.exit(EXIT_CODE_SUCCESS)
        else:
            _logger.error("全自动化工作流执行失败！")
            sys.exit(EXIT_CODE_ERROR)

    except KeyboardInterrupt:
        _logger.warning("工作流被用户中断")
        sys.exit(EXIT_CODE_USER_INTERRUPT)

    except Exception as e:
        _logger.error(f"工作流执行异常: {str(e)}", exc_info=True)
        sys.exit(EXIT_CODE_ERROR)


if __name__ == "__main__":
    main()
