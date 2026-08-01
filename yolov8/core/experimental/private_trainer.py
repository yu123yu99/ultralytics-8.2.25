#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
私有化增量精调器 (Private Trainer)
支持基于本地 mined_samples 的低优先级后台精调。
"""

import threading
from pathlib import Path
from ultralytics import YOLO
from yolov8.utils.common.event_bus import event_bus
from yolov8.utils.common.standardized_logger import get_logger
from yolov8.utils.training_dataset_guard import (
    enforce_training_dataset_guard,
)
from typing import Any, Optional

logger = get_logger(__name__)

class PrivateTrainer:
    """边缘侧私有化增量训练引擎"""
    
    def __init__(
        self,
        base_model: str,
        dataset_yaml: str,
        mined_samples_dir: str = "mined_samples",
        train_project: str = "runs/private_finetune",
        device: str = "auto",
        workers: int = 2,
        config_manager: Any = None,
    ):
        self.base_model = base_model
        self.dataset_yaml = dataset_yaml
        self.mined_samples_dir = Path(mined_samples_dir)
        self.train_project = train_project
        self.device = device
        self.workers = workers
        if config_manager is None:
            from yolov8.utils.config import get_config_manager

            config_manager = get_config_manager()
        self._config_manager = config_manager
        self.is_training = False
        self._thread: Optional[threading.Thread] = None

    def start_finetune(self, epochs: int = 5, imgsz: int = 640):
        """🔴 启动后台精调"""
        if self.is_training:
            return False

        enforce_training_dataset_guard(
            self.dataset_yaml,
            epochs,
            self._config_manager,
        )
            
        self.is_training = True
        self._thread = threading.Thread(
            target=self._train_worker, 
            args=(epochs, imgsz), 
            daemon=True
        )
        self._thread.start()
        return True

    def _publish_status(self, payload: dict) -> None:
        try:
            event_bus.publish("TRAIN_STATUS", payload, sender="PrivateTrainer")
        except Exception as exc:
            logger.debug("PrivateTrainer status publish failed: %s", exc, exc_info=True)

    def _train_worker(self, epochs: int, imgsz: int):
        try:
            self._publish_status({
                "action": "finetune_start",
                "model": self.base_model
            })
            
            # 使用 Ultralytics 原生训练接口
            model = YOLO(self.base_model)
            results = model.train(
                data=self.dataset_yaml,
                epochs=epochs,
                imgsz=imgsz,
                device=self.device,
                workers=self.workers,
                exist_ok=True,
                project=self.train_project
            )
            
            # 发布训练成功审计
            self._publish_status({
                "action": "finetune_success",
                "map50": results.results_dict.get('metrics/mAP50(B)', 0.0)
            })
            
        except Exception as e:
            self._publish_status({
                "action": "finetune_failed",
                "error": str(e)
            })
        finally:
            self.is_training = False

    def check_mined_samples_threshold(self, threshold: int = 500) -> bool:
        """检查挖掘样本是否达到精调阈值"""
        if not self.mined_samples_dir.exists():
            return False
            
        count = len([
            path for path in self.mined_samples_dir.iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".png"}
        ])
        return count >= threshold
