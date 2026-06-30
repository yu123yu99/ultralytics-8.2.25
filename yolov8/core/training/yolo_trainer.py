#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOTrainer 实现类
继承自 AbstractTrainer，直接调用 Ultralytics 引擎，支持断点续训、多 GPU 训练。
"""
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Union

from yolov8.core.interfaces import AbstractTrainer
from yolov8.core.trainer_utils import (
    get_config_value,
    record_training_failure,
    record_training_start,
    record_training_success,
    setup_distributed,
    setup_training_monitor,
    update_training_stats,
)
from yolov8.utils.common.standardized_logger import get_logger
from yolov8.utils.dataset_registry import resolve_active_dataset_config
from yolov8.utils.model_loader import load_yolo_module_with_retry
from yolov8.utils.path import get_path_helper

class YOLOTrainer(AbstractTrainer):
    """
    YOLO 模型训练封装类。
    遵循绝对禁忌：不处理 API，参数全部从全局配置读取。
    """

    def __init__(self, config_manager: Any):
        """
        初始化 YOLOTrainer。
        
        Args:
            config_manager: 配置管理器实例（ConfigManager）
        """
        self.config = config_manager
        self.logger = get_logger(__name__)
        self.path_helper = get_path_helper()
        self.model = None
        self.train_params = {}
        self._is_stopped = False

    def setup(self, config: Optional[Any] = None) -> None:
        """
        根据配置初始化训练环境。
        """
        cfg = config or self.config
        self.logger.info("Initializing YOLO trainer environment...")

        # 1. 加载 Ultralytics YOLO 类
        _, YOLO = load_yolo_module_with_retry(logger=self.logger)
        if YOLO is None:
            raise RuntimeError("Failed to load Ultralytics YOLO module.")

        # 2. 获取模型路径
        model_name = get_config_value(cfg, "training.model_path") or str(self.path_helper.get_model_path("train"))
        # 如果是相对路径，尝试通过 path_helper 定位
        if not os.path.isabs(model_name):
             model_path = self.path_helper.get_model_path("train") if hasattr(self.path_helper, "get_model_path") else model_name
        else:
             model_path = model_name

        self.logger.info(f"Loading base model from: {model_path}")
        self.model = YOLO(model_path)

        # 3. 设置训练参数 (严格从 config.yaml 读取)
        distributed, device = setup_distributed(cfg, self.logger)
        
        self.train_params = {
            "data": get_config_value(cfg, "training.data_config") or str(self.path_helper.get_dataset_config()),
            "epochs": get_config_value(cfg, "training.epochs"),
            "batch": get_config_value(cfg, "training.batch", default=get_config_value(cfg, "training.batch_size")),
            "imgsz": get_config_value(cfg, "training.imgsz"),
            "device": device,
            "optimizer": get_config_value(cfg, "training.optimizer"),
            "lr0": get_config_value(cfg, "training.lr0", default=get_config_value(cfg, "training.learning_rate")),
            "amp": get_config_value(cfg, "training.amp"),
            "project": str(self.path_helper.get_train_output_dir()),
            "name": get_config_value(cfg, "training.name"),
            "save": get_config_value(cfg, "training.save"),
            "exist_ok": True,
        }

        # 4. 注册回调（如果定义了监控器）
        monitor = setup_training_monitor(cfg, self.logger, self.path_helper)
        if monitor and hasattr(self.model, "add_callback"):
            from yolov8.utils.training_callbacks import create_training_monitor_callback
            cb = create_training_monitor_callback(monitor, self.logger)
            self.model.add_callback("on_train_epoch_end", cb.on_train_epoch_end)

    def train(self, **kwargs) -> Any:
        """
        执行训练主循环。支持通过 kwargs 临时覆盖参数。
        """
        if self.model is None:
            self.setup()

        params = self.train_params.copy()
        params.update(kwargs)

        self.logger.info(f"Starting training with params: {params}")
        try:
            results = self.model.train(**params)
            self.logger.info("Training completed successfully.")
            return results
        except Exception as e:
            self.logger.error(f"Training failed with error: {e}")
            raise

    def resume(self, checkpoint_path: str) -> None:
        """
        从检查点恢复训练。
        
        Args:
            checkpoint_path: .pt 检查点路径
        """
        self.logger.info(f"Resuming training from checkpoint: {checkpoint_path}")
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        # 在 Ultralytics 中，resume 可以通过 model.train(resume=True) 触发，
        # 但通常建议重新加载模型实例
        from ultralytics import YOLO
        self.model = YOLO(checkpoint_path)
        return self.train(resume=True)

    def stop(self) -> None:
        """安全终止训练。"""
        self.logger.info("Stopping training...")
        self._is_stopped = True
        if self.model is not None:
            stop_hook = getattr(self.model, "stop", None)
            if callable(stop_hook):
                stop_hook()
        # Ultralytics 内部通常需要通过信号或在回调中抛出异常来停止，
        # 这里记录状态位。


class _CanonicalYOLOTrainer(AbstractTrainer):
    """Canonical training implementation shared by CLI and main.py."""

    def __init__(self, config_manager: Any):
        self.config = config_manager
        self.logger = get_logger(__name__)
        self.path_helper = get_path_helper()
        self.model = None
        self.model_path = ""
        self.train_params: Dict[str, Any] = {}
        self._is_stopped = False

    def _resolve_model_path(self, cfg: Any) -> str:
        configured_model = get_config_value(
            cfg,
            "training.model_path",
            default=get_config_value(
                cfg,
                "model.weights_path",
                default=get_config_value(cfg, "model.paths.train"),
            ),
        )
        configured_model = str(configured_model or self.path_helper.get_model_path("train"))
        configured_path = Path(configured_model)

        if configured_path.is_absolute():
            return str(configured_path)

        if hasattr(self.path_helper, "resolve_model_path"):
            resolved_path = Path(self.path_helper.resolve_model_path(configured_model))
        else:
            resolved_path = configured_path

        if resolved_path.exists():
            return str(resolved_path)

        if hasattr(self.path_helper, "get_model_dir"):
            candidate = Path(self.path_helper.get_model_dir()) / configured_path.name
            if candidate.exists():
                return str(candidate)

        return str(resolved_path)

    def _resolve_data_config(self, cfg: Any) -> str:
        active_dataset = resolve_active_dataset_config(config=cfg)
        if active_dataset:
            return active_dataset
        data_config = get_config_value(
            cfg,
            "training.data_config",
            default=get_config_value(
                cfg,
                "data.dataset_path",
                default=get_config_value(cfg, "paths.data_config", default=get_config_value(cfg, "dataset.config")),
            ),
        )
        if data_config:
            return str(data_config)
        return str(self.path_helper.get_dataset_config())

    def _resolve_project_dir(self, cfg: Any) -> str:
        project_dir = get_config_value(
            cfg,
            "training.project",
            default=get_config_value(cfg, "model.export_dir", default=None),
        )
        if project_dir:
            return str(project_dir)
        return str(self.path_helper.get_train_output_dir())

    def setup(self, config: Optional[Any] = None) -> None:
        cfg = config or self.config
        self.logger.info("Initializing YOLO trainer environment...")

        _, yolo_cls = load_yolo_module_with_retry(logger=self.logger)
        if yolo_cls is None:
            raise RuntimeError("Failed to load Ultralytics YOLO module.")

        self.model_path = self._resolve_model_path(cfg)
        self.logger.info(f"Loading base model from: {self.model_path}")
        self.model = yolo_cls(self.model_path)

        _distributed, device = setup_distributed(cfg, self.logger)
        self.train_params = {
            "data": self._resolve_data_config(cfg),
            "epochs": get_config_value(cfg, "training.epochs"),
            "batch": get_config_value(
                cfg,
                "training.batch_size",
                default=get_config_value(cfg, "training.batch"),
            ),
            "imgsz": get_config_value(cfg, "training.imgsz"),
            "device": device,
            "optimizer": get_config_value(cfg, "training.optimizer"),
            "lr0": get_config_value(
                cfg,
                "training.learning_rate",
                default=get_config_value(cfg, "training.lr0"),
            ),
            "amp": get_config_value(cfg, "training.amp"),
            "resume": get_config_value(cfg, "training.resume"),
            "project": self._resolve_project_dir(cfg),
            "name": get_config_value(cfg, "training.name"),
            "save": get_config_value(cfg, "training.save"),
            "exist_ok": True,
        }

        monitor = setup_training_monitor(cfg, self.logger, self.path_helper)
        if monitor and hasattr(self.model, "add_callback"):
            from yolov8.utils.training_callbacks import create_training_monitor_callback

            callback = create_training_monitor_callback(monitor, self.logger)
            self.model.add_callback("on_train_epoch_end", callback.on_train_epoch_end)

    def run(self) -> Any:
        return self.train()

    def train(self, **kwargs) -> Any:
        if self.model is None:
            self.setup()

        params = self.train_params.copy()
        params.update(kwargs)

        self.logger.info(f"Starting training with params: {params}")
        record_training_start()
        training_start = time.time()

        try:
            results = self.model.train(**params)
        except KeyboardInterrupt:
            record_training_failure()
            self.logger.warning("Training interrupted; latest checkpoint should be preserved.")
            raise
        except Exception:
            record_training_failure()
            raise

        record_training_success()
        update_training_stats(time.time() - training_start, params, results)
        self.logger.info("Training completed successfully.")
        return results

    def resume(self, checkpoint_path: str) -> Any:
        self.logger.info(f"Resuming training from checkpoint: {checkpoint_path}")
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        _, yolo_cls = load_yolo_module_with_retry(logger=self.logger)
        if yolo_cls is None:
            raise RuntimeError("Failed to load Ultralytics YOLO module.")

        self.model = yolo_cls(checkpoint_path)
        self.model_path = checkpoint_path
        return self.train(resume=True)

    def stop(self) -> None:
        self.logger.info("Stopping training...")
        self._is_stopped = True
        if self.model is not None:
            stop_hook = getattr(self.model, "stop", None)
            if callable(stop_hook):
                stop_hook()


YOLOTrainer = _CanonicalYOLOTrainer
