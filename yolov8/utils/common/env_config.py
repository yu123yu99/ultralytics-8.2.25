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
import json
import logging
import contextlib
from copy import deepcopy
from pathlib import Path
from typing import Optional, Dict, Any, Union, List, Tuple
from threading import Lock
from yolov8.utils.config_migration import canonicalize_config_key, migrate_config_dict

# 跨平台文件锁处理
if os.name == 'nt':
    import msvcrt
else:
    import fcntl

logger = logging.getLogger(__name__)

# --- 1. 配置模型 (Pydantic 验证器) ---

try:
    from pydantic import BaseModel, Field
    PYDANTIC_AVAILABLE = True
except ImportError:
    PYDANTIC_AVAILABLE = False
    class BaseModel: pass # 占位

class TrainingConfig(BaseModel):
    epochs: int = 100
    batch_size: int = 16
    learning_rate: float = 0.01

class SystemConfig(BaseModel):
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    version: str = "1.0.0"


def _deep_merge_dicts(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge_dicts(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged

# --- 2. 配置管理器 (ConfigManager) ---

class ConfigManager:
    """配置读取、写入与单例管理"""
    _instance = None
    _lock = Lock()
    
    # ✅ 默认核心配置模板，用于自愈恢复
    _DEFAULT_CONFIG = {
        "version": "8.4.19",
        "model": {
            "type": "yolov8n.pt",
            "path": "yolov8/weights/yolov8n.pt",
            "dir": "yolov8/weights",
            "search_paths": ["yolov8/weights"]
        },
        "prediction": {
            "conf": 0.25,
            "iou": 0.7,
            "device": "auto",
            "sys_mem_yellow_pct": 80.0,
            "sys_mem_orange_pct": 85.0,
            "max_sys_mem_pct": 92.0,
            "gpu_mem_yellow_pct": 80.0,
            "gpu_mem_orange_pct": 85.0,
            "max_gpu_mem_pct": 90.0,
            "degradation_ratio": 0.7
        },
        "training": {
            "epochs": 200,
            "batch_size": 16,
            "batch": 16,
            "imgsz": 640,
            "workers": 8,
            "max_workers": 4,
            "max_workers_windows": 2,
            "cpu_count_fallback": 4,
            "optimizer": "SGD",
            "learning_rate": 0.01,
            "lr0": 0.01,
            "name": "train",
            "save": True,
            "save_period": -1,
            "amp": True,
            "early_stopping": {
                "enabled": False,
                "patience": 50
            },
            "oom_retry": {
                "max_retries": 3,
                "release_delay_sec": 2.0
            },
            "evolution": {
                "generations": 5,
                "population_size": 3,
                "trial_epochs": 5
            }
        },
        "validation": {
            "imgsz": 640,
            "batch": 16,
            "device": "auto",
            "workers": 0,
            "conf": 0.001,
            "iou": 0.6,
            "plots": True,
            "save_json": True,
            "hard_example_export": {
                "iou_threshold": 0.3,
                "conf_threshold": 0.25,
                "max_export": 0,
            },
        },
        "tools": {
            "auto_label": {
                "default_input_dir": "data/samples",
                "default_output_dir": "data/labels/auto_samples",
                "default_model": "yolov8/weights/yolov8n.pt",
                "conf_threshold": 0.5,
                "iou_threshold": 0.45,
                "imgsz": 640,
                "device": "auto"
            }
        },
        "data_split": {
            "images_dir": "data/images",
            "labels_dir": "data/labels",
            "output_dir": "data/VOCdevkit",
            "train_rate": 0.8,
            "val_rate": 0.1,
            "test_rate": 0.1,
            "random_seed": 42,
            "use_hardlinks": False,
            "progress_interval": 100
        },
        "data_pipeline": {
            "image": {
                "extensions": [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
            }
        },
        "nvr": {
            "clip_dir": "data/nvr_clips"
        },
        "audit": {
            "db_path": "data/audit.db"
        },
        "retention": {
            "max_days": 30,
            "min_free_gb": 10.0,
            "check_interval_h": 1.0
        },
        "security": {
            "trusted_model_dirs": ["yolov8/weights", "weights", "runs", "tests"]
        },
        "workflow": {
            "max_retries": 3,
            "project_name": "default_project",
            "auto_data_prep": False,
            "auto_train": True,
            "auto_optimize": True,
            "auto_deploy": True,
            "state_ttl_days": 7,
            "scripts": {
                "python": sys.executable,
                "main": "main.py"
            },
            "timeout": {
                "optimization": 600
            }
        },
        "gui": {
            "defaults": {
                "alert_rules": {
                    "enabled": True,
                    "condition_min_count": 1,
                    "condition_min_conf": 0.4,
                    "conf_step": 0.05,
                    "cooldown_sec": 15.0,
                    "cooldown_step_sec": 5.0,
                    "test_conf": 0.85,
                    "replay_lookback_days": 7,
                    "log_action_enabled": True,
                    "modbus_default_value": 1,
                    "mqtt_topic": "yolo/alerts",
                },
                "open_vocab": {
                    "conf": 0.25,
                    "conf_step": 0.05,
                },
                "rtsp_manager": {
                    "frame_refresh_interval_ms": 100,
                    "status_refresh_interval_ms": 2000,
                    "policy_conf": 0.25,
                    "policy_conf_step": 0.05,
                    "policy_enabled": True,
                },
                "dataset_curation": {
                    "autolabel_conf": 0.25,
                    "autolabel_conf_step": 0.05,
                },
                "api_server": {
                    "host": "127.0.0.1",
                    "port": 8000,
                    "grpc_enabled": False,
                    "health_check_interval_ms": 5000,
                    "health_timeout_sec": 2.0,
                },
                "automl": {
                    "max_trials": 10,
                    "epochs_per_trial": 30,
                },
                "calibration": {
                    "camera_index": 0,
                    "board_width": 9,
                    "board_height": 6,
                    "square_size_mm": 25.0,
                    "target_frames": 20,
                    "min_frames_to_calibrate": 5,
                    "recommended_frames": 10,
                },
                "audit_log": {
                    "nvr_refresh_interval_ms": 2000,
                    "storage_refresh_interval_ms": 5000,
                    "retention_max_days": 30,
                    "retention_min_free_gb": 10.0,
                    "retention_check_interval_h": 1.0,
                },
                "dataset_mix": {
                    "initial_source_weights": [0.8, 0.2],
                    "source_default_weight": 1.0,
                    "weight_step": 0.1,
                },
                "dataset_augmentation": {
                    "copies_per_image": 3,
                    "copy_original": True,
                    "flip_h_enabled": True,
                    "flip_v_enabled": False,
                    "rotate_enabled": True,
                    "bright_enabled": True,
                    "hsv_enabled": True,
                    "noise_enabled": True,
                    "blur_enabled": False,
                    "scale_enabled": False,
                    "cutout_enabled": False,
                    "mosaic_enabled": True,
                },
                "protocol_hub": {
                    "modbus_host": "127.0.0.1",
                    "modbus_port": 502,
                    "modbus_unit_id": 1,
                    "modbus_timeout_sec": 3.0,
                    "modbus_read_count": 10,
                    "modbus_poll_interval_ms": 2000,
                    "modbus_write_value": "0",
                    "mqtt_host": "127.0.0.1",
                    "mqtt_port": 1883,
                    "mqtt_client_id": "yolov8_gui",
                    "mqtt_publish_topic": "factory/alerts",
                    "mqtt_subscribe_topic": "factory/#",
                },
                "notification_hub": {
                    "smtp_port": 465,
                    "cooldown_min": 5.0,
                    "wxwork_url_placeholder": "https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=...",
                    "dingtalk_url_placeholder": "https://oapi.dingtalk.com/robot/send?access_token=...",
                    "smtp_host_placeholder": "smtp.qq.com",
                    "smtp_user_placeholder": "sender@example.com",
                    "smtp_to_placeholder": "receiver@example.com",
                },
                "mlops": {
                    "refresh_interval_ms": 3000,
                    "drift_threshold_pct": 10.0,
                    "idle_start_hour": 2,
                    "idle_end_hour": 6,
                    "max_auto_train_count": 5,
                },
                "model_library": {
                    "cleanup_keep_groups": 5,
                    "ab_candidate_ratio_pct": 30,
                    "ab_metric_step": 0.1,
                    "ab_stop_loss_step": 1.0,
                    "ab_stop_loss_alert_pct": 20.0,
                    "ab_stop_loss_fps_pct": 15.0,
                    "ab_stop_loss_hit_pct": 10.0,
                },
                "deploy": {
                    "platform": "edge",
                    "export_onnx_enabled": True,
                    "trt_fp16_enabled": True,
                    "benchmark_runs": 50,
                    "restore_config_enabled": True,
                    "restore_ops_enabled": True,
                    "restore_weights_enabled": True,
                },
                "compression": {
                    "quantization_enabled": True,
                    "pruning_enabled": True,
                    "quant_type": "int8",
                    "prune_ratio": 0.2,
                    "prune_step": 0.05,
                    "min_accuracy": 0.0,
                    "min_accuracy_step": 0.01,
                },
                "prune": {
                    "type": "unstructured",
                    "ratio": 0.30,
                    "ratio_step": 0.05,
                },
                "profiler": {
                    "default_device": "cpu",
                    "default_imgsz": 640,
                    "repeat_count": 10,
                },
            },
        },
        "automl": {
            "n_trials": 50,
            "metric": "map50",
            "quantum": {
                "initial_temperature": 1.0,
                "cooling_rate": 0.95,
                "max_iterations": 20,
                "random_seed": None
            }
        },
        "automl_agent": {
            "enabled": True,
            "max_trials": 50,
            "optimization_target": "map50-95",
            "diminishing_returns_tolerance": 0.001,
            "integer_params": ["batch"],
            "hyperparameter_space": {
                "lr0": [0.001, 0.01],
                "batch": [8, 32],
                "momentum": [0.9, 0.98],
                "weight_decay": [0.0001, 0.001]
            }
        },
        "cluster": {
            "task_bind_host": "0.0.0.0",
            "task_port": 57422
        },
        "web_mirror": {
            "host": "0.0.0.0",
            "port": 5000
        },
        "twin_streamer": {
            "host": "0.0.0.0",
            "port": 8765,
            "max_fps": 10.0,
            "max_clients": 16,
            "compress": False
        },
        "opcua": {
            "endpoint": "opc.tcp://127.0.0.1:4840",
            "namespace": "urn:factory:plc",
            "timeout_sec": 10.0,
            "reconnect_sec": 30.0,
            "security_mode": "None",
            "username": None,
            "password": None
        },
        "api": {
            "host": "0.0.0.0",
            "port": 8000,
            "reload": False,
            "inference_proxy": {
                "url": "http://127.0.0.1:8080/inference",
                "timeout_sec": 2.0,
                "redirect_levels": ["critical", "warning"]
            },
            "grpc": {
                "bind_host": "[::]",
                "port": 50051,
                "max_workers": 10,
                "max_batch_size": 8,
                "device": "auto"
            }
        },
        "paths": {
            "outputs": {"root": "runs"},
            "reports": {"root": "runs/reports"},
            "specialized_data": {"root": "data/specialized"},
            "logs": {"root": "logs"}
        },
        "specialized_trainer": {
            "data_root": "data/specialized",
            "min_samples_to_tune": 50
        },
        "performance_tracking": {
            "enabled": False,
            "history_dir": "runs/reports/performance",
            "alert_threshold": 0.05,
            "min_fps": 10.0,
            "max_latency": 0.2,
            "min_precision": 0.5,
            "min_recall": 0.5
        }
    }

    def __init__(self, config_name: Union[str, Path] = "config.yaml"):
        self.config_name = str(config_name)
        self._config_file, self._defaults_file = self._resolve_config_paths(self.config_name)
        self.config_path = str(self._config_file)
        self._lock_file = self._config_file.with_suffix('.lock')
        self._base_data: Dict[str, Any] = {}
        self._user_data: Dict[str, Any] = {}
        self.data = self._load()

    @contextlib.contextmanager
    def transaction_lock(self):
        """文件级别的跨进程事务锁 (V2.5 审计强制要求)"""
        with self._lock: # 先获取线程锁
            f = None
            try:
                self._lock_file.parent.mkdir(parents=True, exist_ok=True)
                f = open(self._lock_file, "w")
                # 获取排他锁
                if os.name == 'nt':
                     msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
                else:
                     fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                yield
            finally:
                if f:
                    try:
                        if os.name == 'nt':
                            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
                        else:
                            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
                    except Exception as _e:
                        logger.debug("Config file lock release failed: %s", _e, exc_info=True)
                    f.close()

    def _resolve_config_paths(self, config_name: str) -> Tuple[Path, Optional[Path]]:
        """
        解析主配置文件与包内默认配置文件。

        主配置文件用于用户覆盖与保存，包内配置文件仅作为默认模板参与合并。
        """
        cwd = Path.cwd()
        config_path = Path(config_name).expanduser()
        package_default = (cwd / "yolov8" / "config.yaml").resolve()

        if config_path.is_absolute() or config_path.parent != Path("."):
            primary = config_path.resolve()
            defaults = package_default if package_default.exists() and package_default != primary else None
            return primary, defaults

        env_config_path = os.getenv("YOLOV8_CONFIG_PATH")
        if env_config_path:
            primary = Path(env_config_path).expanduser().resolve()
            defaults = package_default if package_default.exists() and package_default != primary else None
            return primary, defaults

        env_config_dir = os.getenv("YOLOV8_CONFIG_DIR")
        if env_config_dir:
            primary = (Path(env_config_dir).expanduser() / config_name).resolve()
            defaults = package_default if package_default.exists() and package_default != primary else None
            return primary, defaults

        user_search_paths = [
            (cwd / config_name).resolve(),
            (cwd / "config" / config_name).resolve(),
            (Path.home() / ".yolov8" / config_name).resolve(),
        ]
        for candidate in user_search_paths:
            if candidate.exists():
                defaults = package_default if package_default.exists() and package_default != candidate else None
                logger.info(f"找到配置文件: {candidate}")
                return candidate, defaults

        primary = (cwd / config_name).resolve()
        defaults = package_default if package_default.exists() and package_default != primary else None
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
        merged_data = deepcopy(self._DEFAULT_CONFIG)

        if self._defaults_file and self._defaults_file.exists():
            merged_data = _deep_merge_dicts(merged_data, self._read_yaml_file(self._defaults_file))
        self._base_data = deepcopy(merged_data)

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
                self._base_data = deepcopy(self._DEFAULT_CONFIG)

        merged_data = migrate_config_dict(merged_data, include_aliases=True)

        try:
            from yolov8.utils.system.config_schema import YOLOConfig

            validated_config = YOLOConfig(**merged_data)
            return validated_config.model_dump()
        except ImportError:
            return merged_data
        except Exception as ve:
            logger.warning(f"配置验证不通过 (自动修复并合并默认值): {ve}")
            return merged_data

    def _save_default(self) -> Dict[str, Any]:
        """当配置文件缺失或解析失败时，返回内置默认值并尝试写入磁盘。"""
        try:
            self._config_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self._config_file, "w", encoding="utf-8") as f:
                yaml.dump(self._DEFAULT_CONFIG, f, default_flow_style=False, sort_keys=False)
            logger.info(f"已写入默认配置文件: {self._config_file}")
        except Exception as e:
            logger.warning(f"写入默认配置失败（将使用内存默认值）: {e}")
        self._user_data = deepcopy(self._DEFAULT_CONFIG)
        return deepcopy(self._DEFAULT_CONFIG)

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
            user_d = self._user_data
            for p in parts[:-1]:
                user_d = user_d.setdefault(p, {})
            user_d[parts[-1]] = value
            self.data = migrate_config_dict(_deep_merge_dicts(self._base_data, self._user_data), include_aliases=True)

    def override(self, key: str, value: Any):
        """向后兼容旧接口命名。"""
        self.set(key, value)

    def save(self) -> bool:
        """带跨进程事务锁的持久化保存 (V2.5 要求)，成功返回 True，失败返回 False"""
        try:
            with self.transaction_lock():
                payload = deepcopy(self._user_data)
                if not payload and self._defaults_file is not None and not self._config_file.exists():
                    return True

                if not payload:
                    payload = deepcopy(self.data)

                self._config_file.parent.mkdir(parents=True, exist_ok=True)
                with open(self._config_file, "w", encoding="utf-8") as f:
                    yaml.dump(payload, f, default_flow_style=False, sort_keys=False, allow_unicode=True)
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
                "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A"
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

    desired_manager = ConfigManager()
    if (
        getattr(_config_manager, "_config_file", None) != getattr(desired_manager, "_config_file", None)
        or getattr(_config_manager, "_defaults_file", None) != getattr(desired_manager, "_defaults_file", None)
    ):
        _config_manager = desired_manager
        config = _config_manager
    return _config_manager

def get_env_manager(): return _env_manager
def load_config(): return _config_manager.data

__all__ = ["ConfigManager", "EnvironmentManager", "get_config_manager", "get_env_manager", "load_config", "config"]
