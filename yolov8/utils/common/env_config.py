#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
统一环境配置工具集 (Consolidated Environment & Config)
整合自:
- config.py
- config_validator.py
- env_manager.py
"""

import os
import sys
import yaml
import logging
import contextlib
from pathlib import Path
from typing import ClassVar, Optional, Dict, Any, Union, Tuple
from threading import Lock
from yolov8.utils.config_migration import canonicalize_config_key, migrate_config_dict
from yolov8.utils.common.runtime_paths import get_package_root, get_runtime_root
from yolov8.utils.system.config_env import apply_env_overrides

# 跨平台文件锁处理
if os.name == "nt":
    import msvcrt
else:
    import fcntl

logger = logging.getLogger(__name__)

# --- 1. 配置模型 (Pydantic 验证器) ---

try:
    from pydantic import BaseModel, Field

    PYDANTIC_AVAILABLE = True
except ImportError:
    from dataclasses import asdict, dataclass, field

    PYDANTIC_AVAILABLE = False

    class BaseModel:
        """Minimal serialization API for environments without Pydantic."""

        def model_dump(self) -> Dict[str, Any]:
            return asdict(self)

        def dict(self) -> Dict[str, Any]:
            return self.model_dump()

    @dataclass
    class TrainingConfig(BaseModel):
        epochs: int = 100
        batch_size: int = 16
        learning_rate: float = 0.01

        def __post_init__(self) -> None:
            self.epochs = int(self.epochs)
            self.batch_size = int(self.batch_size)
            self.learning_rate = float(self.learning_rate)

    @dataclass
    class SystemConfig(BaseModel):
        training: TrainingConfig | Dict[str, Any] = field(
            default_factory=TrainingConfig
        )
        version: str = "1.0.0"

        def __post_init__(self) -> None:
            if isinstance(self.training, dict):
                self.training = TrainingConfig(**self.training)
            if not isinstance(self.training, TrainingConfig):
                raise TypeError("training must be a TrainingConfig or mapping")
            self.version = str(self.version)
else:

    class TrainingConfig(BaseModel):
        epochs: int = 100
        batch_size: int = 16
        learning_rate: float = 0.01

    class SystemConfig(BaseModel):
        training: TrainingConfig = Field(default_factory=TrainingConfig)
        version: str = "1.0.0"


def fast_deepcopy(obj):
    """超轻量无循环引用的深拷贝，比 copy.deepcopy 快上百倍"""
    if isinstance(obj, dict):
        return {k: fast_deepcopy(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [fast_deepcopy(x) for x in obj]
    elif isinstance(obj, (set, tuple)):
        return type(obj)(fast_deepcopy(x) for x in obj)
    else:
        return obj


def _deep_merge_dicts(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = {}
    for k, v in base.items():
        if k in override:
            ov = override[k]
            if isinstance(v, dict) and isinstance(ov, dict):
                merged[k] = _deep_merge_dicts(v, ov)
            elif isinstance(ov, dict):
                merged[k] = _deep_merge_dicts({}, ov)
            elif isinstance(ov, list):
                merged[k] = fast_deepcopy(ov)
            else:
                merged[k] = ov
        else:
            if isinstance(v, dict):
                merged[k] = _deep_merge_dicts(v, {})
            elif isinstance(v, list):
                merged[k] = fast_deepcopy(v)
            else:
                merged[k] = v

    for k, ov in override.items():
        if k not in base:
            if isinstance(ov, dict):
                merged[k] = _deep_merge_dicts({}, ov)
            elif isinstance(ov, list):
                merged[k] = fast_deepcopy(ov)
            else:
                merged[k] = ov
    return merged


# --- 2. 配置管理器 (ConfigManager) ---


class ConfigManager:
    """配置读取、写入与单例管理"""

    _instance = None
    _lock = Lock()

    # ✅ 默认核心配置模板，用于自愈恢复
    _DEFAULT_CONFIG: ClassVar[Dict[str, Any]] = {}

    def __new__(cls, config_name: Union[str, Path] = "config.yaml", *args, **kwargs):
        # 检测是否处于 pytest 测试环境中
        import sys

        is_pytest = "pytest" in sys.modules or "PYTEST_CURRENT_TEST" in os.environ

        name_str = str(config_name).lower().strip()
        is_default = name_str in ("config.yaml", "config/config.yaml") or name_str == ""

        if is_default and not is_pytest:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                return cls._instance
        return super().__new__(cls)

    def __init__(self, config_name: Union[str, Path] = "config.yaml"):
        import sys

        is_pytest = "pytest" in sys.modules or "PYTEST_CURRENT_TEST" in os.environ
        if not is_pytest and hasattr(self, "_initialized") and self._initialized:
            return
        self.config_name = str(config_name)
        self._config_file, self._defaults_file = self._resolve_config_paths(
            self.config_name
        )
        self.config_path = str(self._config_file)
        self._lock_file = self._config_file.with_suffix(".lock")
        self._base_data: Dict[str, Any] = {}
        self._user_data: Dict[str, Any] = {}
        self._cached_env_keys = (
            os.getenv("YOLOV8_CONFIG_PATH", ""),
            os.getenv("YOLOV8_CONFIG_DIR", ""),
            os.getenv("YOLOV8_HOME", ""),
            os.getenv("YOLOV8_PROJECT_ROOT", ""),
        )
        self.data = self._load()
        self._initialized = True

    @contextlib.contextmanager
    def transaction_lock(self):
        """文件级别的跨进程事务锁 (V2.5 审计强制要求)"""
        with self._lock:  # 先获取线程锁
            self._lock_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self._lock_file, "w") as lock_file:
                try:
                    # 获取排他锁
                    if os.name == "nt":
                        msvcrt.locking(lock_file.fileno(), msvcrt.LK_LOCK, 1)
                    else:
                        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                    yield
                finally:
                    try:
                        if os.name == "nt":
                            msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
                        else:
                            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
                    except Exception as _e:
                        logger.debug(
                            "Config file lock release failed: %s", _e, exc_info=True
                        )

    def _resolve_config_paths(self, config_name: str) -> Tuple[Path, Optional[Path]]:
        """
        解析主配置文件与包内默认配置文件。

        主配置文件用于用户覆盖与保存，包内配置文件仅作为默认模板参与合并。
        """
        cwd = Path.cwd()
        config_path = Path(config_name).expanduser()
        cwd_package_default = (cwd / "yolov8" / "config.yaml").resolve()
        package_default = (
            cwd_package_default
            if cwd_package_default.exists()
            else (get_package_root() / "config.yaml").resolve()
        )

        if config_path.is_absolute() or config_path.parent != Path("."):
            primary = config_path.resolve()
            defaults = (
                package_default
                if package_default.exists() and package_default != primary
                else None
            )
            return primary, defaults

        env_config_path = os.getenv("YOLOV8_CONFIG_PATH")
        if env_config_path:
            primary = Path(env_config_path).expanduser().resolve()
            defaults = (
                package_default
                if package_default.exists() and package_default != primary
                else None
            )
            return primary, defaults

        env_config_dir = os.getenv("YOLOV8_CONFIG_DIR")
        if env_config_dir:
            primary = (Path(env_config_dir).expanduser() / config_name).resolve()
            defaults = (
                package_default
                if package_default.exists() and package_default != primary
                else None
            )
            return primary, defaults

        user_search_paths = [
            (cwd / config_name).resolve(),
            (cwd / "config" / config_name).resolve(),
            (get_runtime_root() / config_name).resolve(),
        ]
        user_search_paths = list(dict.fromkeys(user_search_paths))
        for candidate in user_search_paths:
            if candidate.exists():
                defaults = (
                    package_default
                    if package_default.exists() and package_default != candidate
                    else None
                )
                logger.info(f"找到配置文件: {candidate}")
                return candidate, defaults

        primary = (get_runtime_root() / config_name).resolve()
        defaults = (
            package_default
            if package_default.exists() and package_default != primary
            else None
        )
        if defaults is not None:
            logger.info(f"使用包内默认配置作为基线: {defaults}")
        return primary, defaults

    def _read_yaml_file(self, path: Path) -> Dict[str, Any]:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
                return data if isinstance(data, dict) else {}
        except Exception as exc:
            logger.warning(f"读取配置文件失败，将忽略该文件: {path} ({exc})")
            return {}

    def _load(self) -> Dict[str, Any]:
        """加载配置，按“内置默认 -> 包内默认 -> 用户覆盖”顺序合并。"""
        merged_data = fast_deepcopy(self._DEFAULT_CONFIG)

        if self._defaults_file and self._defaults_file.exists():
            merged_data = _deep_merge_dicts(
                merged_data, self._read_yaml_file(self._defaults_file)
            )
        self._base_data = fast_deepcopy(merged_data)

        if self._config_file.exists():
            self._user_data = migrate_config_dict(
                self._read_yaml_file(self._config_file),
                include_aliases=False,
                drop_aliases=True,
            )
            merged_data = _deep_merge_dicts(merged_data, self._user_data)
        else:
            self._user_data = {}
            if self._defaults_file is None:
                merged_data = self._save_default()
                self._base_data = fast_deepcopy(self._DEFAULT_CONFIG)

        merged_data = migrate_config_dict(merged_data, include_aliases=True)
        merged_data = apply_env_overrides(merged_data)

        res_data = None
        try:
            from yolov8.utils.system.config_schema import YOLOConfig

            validated_config = YOLOConfig(**merged_data)
            res_data = validated_config.model_dump()
        except ImportError:
            res_data = merged_data
        except Exception as ve:
            logger.critical(
                f"🚨 [CRITICAL] 配置文件验证失败! 发生严重格式或参数错误: {ve}"
            )
            # 尝试加载稳定版配置 config.yaml.stable 进行自愈
            stable_file = self._config_file.parent / "config.yaml.stable"
            if stable_file.exists():
                logger.warning(f"🛡️ 正在尝试从稳定版备份配置文件自愈恢复: {stable_file}")
                try:
                    stable_data = self._read_yaml_file(stable_file)
                    if stable_data:
                        stable_data = migrate_config_dict(
                            stable_data, include_aliases=True
                        )
                        logger.info("✅ 成功从稳定版配置自愈恢复")
                        res_data = stable_data
                except Exception as se:
                    logger.error(f"❌ 稳定版配置文件载入失败: {se}")

            if res_data is None:
                logger.warning("⚠️ 无法从稳定版自愈，将回退到内置默认配置基线")
                res_data = self._base_data

        if getattr(self, "_initialized", False) and res_data:
            try:
                from yolov8.utils.common.event_bus import event_bus

                event_bus.publish("CONFIG_RELOADED", res_data, sender="ConfigManager")
            except Exception as exc:
                logger.warning("Failed to publish CONFIG_RELOADED event: %s", exc)

        return res_data

    def _save_default(self) -> Dict[str, Any]:
        """当配置文件缺失或解析失败时，返回内置默认值并尝试写入磁盘。"""
        try:
            self._config_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self._config_file, "w", encoding="utf-8") as f:
                yaml.dump(
                    self._DEFAULT_CONFIG, f, default_flow_style=False, sort_keys=False
                )
            logger.info(f"已写入默认配置文件: {self._config_file}")
        except Exception as e:
            logger.warning(f"写入默认配置失败（将使用内存默认值）: {e}")
        self._user_data = fast_deepcopy(self._DEFAULT_CONFIG)
        return fast_deepcopy(self._DEFAULT_CONFIG)

    def get(self, key, default: Any = None) -> Any:
        """带锁的配置读取，支持字符串点路径（'a.b.c'）和列表路径（['a', 'b', 'c']）"""
        with self._lock:
            if key == "model.type":
                for source in (self._user_data, self._base_data):
                    if not isinstance(source, dict):
                        continue
                    for candidate in (
                        "prediction.model_path",
                        "model.type",
                        "model.path",
                        "model.weights_path",
                    ):
                        current = source
                        found = True
                        for part in candidate.split("."):
                            if isinstance(current, dict) and part in current:
                                current = current[part]
                            else:
                                found = False
                                break
                        if found and current not in (None, ""):
                            return current

            if isinstance(key, (list, tuple)):
                parts = list(key)
            else:
                parts = str(key).split(".")
            val = self.data
            for p in parts:
                if isinstance(val, dict):
                    val = val.get(p)
                else:
                    return default
            return val if val is not None else default

    def set(self, key: str, value: Any):
        """带锁的配置写入"""
        with self._lock:
            canonical_key = canonicalize_config_key(key)
            parts = canonical_key.split(".")
            val_copied = fast_deepcopy(value)

            # 尝试加载验证器并在临时数据上校验，确保事务一致性 (Fail-Fast)
            try:
                from yolov8.utils.system.config_schema import YOLOConfig

                temp_data = fast_deepcopy(self.data)
                temp_d = temp_data
                for p in parts[:-1]:
                    temp_d = temp_d.setdefault(p, {})
                temp_d[parts[-1]] = val_copied

                # 同步别名规则至 temp_data
                from yolov8.utils.config_migration import MIGRATION_RULES

                for rule in MIGRATION_RULES:
                    if rule["canonical"] == canonical_key:
                        for mirror_path in rule["mirror_to"]:
                            mirror_parts = mirror_path.split(".")
                            cursor = temp_data
                            for mp in mirror_parts[:-1]:
                                cursor = cursor.setdefault(mp, {})
                            cursor[mirror_parts[-1]] = val_copied
                        break

                # 校验修改后的完整数据
                YOLOConfig(**temp_data)
            except ImportError:
                pass
            except Exception as ve:
                logger.error(f"Pydantic validation failed during set('{key}'): {ve}")
                raise ValueError(
                    f"配置验证失败: 参数 '{key}' 的值 '{value}' 无效或格式不正确: {ve}"
                ) from ve

            # 1. 原地修改 self._user_data
            user_d = self._user_data
            for p in parts[:-1]:
                user_d = user_d.setdefault(p, {})
            user_d[parts[-1]] = val_copied

            # 2. 原地修改 self.data
            data_d = self.data
            for p in parts[:-1]:
                data_d = data_d.setdefault(p, {})
            data_d[parts[-1]] = val_copied

            # 3. 同步别名规则
            from yolov8.utils.config_migration import MIGRATION_RULES

            for rule in MIGRATION_RULES:
                if rule["canonical"] == canonical_key:
                    for mirror_path in rule["mirror_to"]:
                        mirror_parts = mirror_path.split(".")
                        cursor = self.data
                        for mp in mirror_parts[:-1]:
                            cursor = cursor.setdefault(mp, {})
                        cursor[mirror_parts[-1]] = val_copied
                    break

    def override(self, key: str, value: Any):
        """向后兼容旧接口命名。"""
        self.set(key, value)

    def save(self) -> bool:
        """带跨进程事务锁的持久化保存 (V2.5 要求)，成功返回 True，失败返回 False"""
        try:
            with self.transaction_lock():
                payload = fast_deepcopy(self._user_data)
                if (
                    not payload
                    and self._defaults_file is not None
                    and not self._config_file.exists()
                ):
                    return True

                if not payload:
                    payload = fast_deepcopy(self.data)

                self._config_file.parent.mkdir(parents=True, exist_ok=True)
                with open(self._config_file, "w", encoding="utf-8") as f:
                    yaml.dump(
                        payload,
                        f,
                        default_flow_style=False,
                        sort_keys=False,
                        allow_unicode=True,
                    )
            return True
        except Exception as e:
            logger.error(f"保存配置失败: {e}")
            return False

    def reload(self) -> None:
        """从磁盘重新加载配置文件（丢弃内存中未保存的修改）"""
        with self._lock:
            self.data = self._load()

    def load(self) -> Dict[str, Any]:
        """兼容旧接口：重新加载并返回当前配置。"""
        self.reload()
        return self.data

    @property
    def config(self) -> Dict[str, Any]:
        """兼容旧代码中的 .config 访问。"""
        return self.data


# 动态加载外部默认配置
try:
    _default_yaml_path = (
        Path(__file__).resolve().parents[2] / "config" / "default_config.yaml"
    )
    if _default_yaml_path.exists():
        with open(_default_yaml_path, "r", encoding="utf-8") as _f:
            _loaded_config = yaml.safe_load(_f) or {}
            ConfigManager._DEFAULT_CONFIG = (
                _loaded_config if isinstance(_loaded_config, dict) else {}
            )
    else:
        logger.warning(
            "未检测到包内默认配置文件: %s，将启用内置极简配置", _default_yaml_path
        )
except Exception as _exc:
    logger.error("加载默认配置文件出错，将启用内置极简配置: %s", _exc)

if not ConfigManager._DEFAULT_CONFIG:
    ConfigManager._DEFAULT_CONFIG = {
        "version": "8.4.19",
        "prediction": {"conf": 0.25, "iou": 0.7, "device": "auto"},
    }

# --- 3. 环境管理器 (EnvironmentManager) ---


class EnvironmentManager:
    """Python 环境与依赖检查"""

    def __init__(self):
        self.current_python = sys.executable

    def check_gpu(self) -> Dict[str, Any]:
        try:
            import torch

            return {
                "available": torch.cuda.is_available(),
                "device_name": torch.cuda.get_device_name(0)
                if torch.cuda.is_available()
                else "N/A",
            }
        except ImportError:
            return {"available": False, "error": "torch not installed"}


# --- 4. 全局快捷函数 ---

_config_manager = ConfigManager()
_env_manager = EnvironmentManager()

# 便捷别名
config = _config_manager


def get_config_manager(config_path: Optional[Union[str, Path]] = None):
    global _config_manager, config
    if config_path is not None:
        return ConfigManager(config_path)

    # 动态探测环境变量漂移以维持向后兼容
    env_path = os.getenv("YOLOV8_CONFIG_PATH", "")
    env_dir = os.getenv("YOLOV8_CONFIG_DIR", "")
    env_home = os.getenv("YOLOV8_HOME", "")
    env_project_root = os.getenv("YOLOV8_PROJECT_ROOT", "")
    current_env_keys = (env_path, env_dir, env_home, env_project_root)

    cached_env_keys = getattr(
        _config_manager,
        "_cached_env_keys",
        (None, None, None, None),
    )
    if current_env_keys != cached_env_keys:
        _config_manager = ConfigManager()
        _config_manager._cached_env_keys = current_env_keys
        config = _config_manager

    return _config_manager


def get_env_manager():
    return _env_manager


def load_config():
    return _config_manager.data


__all__ = [
    "ConfigManager",
    "EnvironmentManager",
    "get_config_manager",
    "get_env_manager",
    "load_config",
    "config",
]
