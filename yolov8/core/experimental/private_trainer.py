#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
私有化增量精调器 (Private Trainer)
支持基于本地 mined_samples 的低优先级后台精调。
"""

import os
import threading
from ultralytics import YOLO
from yolov8.utils.common.event_bus import event_bus
from typing import Optional, List, Dict, Any

class PrivateTrainer:
    """边缘侧私有化增量训练引擎"""
    
    def __init__(self, base_model: str, dataset_yaml: str):
        self.base_model = base_model
        self.dataset_yaml = dataset_yaml
        self.is_training = False
        self._thread: Optional[threading.Thread] = None

    def start_finetune(self, epochs: int = 5, imgsz: int = 640):
        """🔴 启动后台精调"""
        if self.is_training:
            return
            
        self.is_training = True
        self._thread = threading.Thread(
            target=self._train_worker, 
            args=(epochs, imgsz), 
            daemon=True
        )
        self._thread.start()

    def _train_worker(self, epochs: int, imgsz: int):
        try:
            event_bus.publish("TRAIN_STATUS", {
                "action": "finetune_start",
                "model": self.base_model
            }, sender="PrivateTrainer")
            
            # 使用 Ultralytics 原生训练接口
            model = YOLO(self.base_model)
            results = model.train(
                data=self.dataset_yaml,
                epochs=epochs,
                imgsz=imgsz,
                device="auto",
                workers=2,
                exist_ok=True,
                project="runs/private_finetune"
            )
            
            # 发布训练成功审计
            event_bus.publish("TRAIN_STATUS", {
                "action": "finetune_success",
                "map50": results.results_dict.get('metrics/mAP50(B)', 0.0)
            }, sender="PrivateTrainer")
            
        except Exception as e:
            event_bus.publish("TRAIN_STATUS", {
                "action": "finetune_failed",
                "error": str(e)
            }, sender="PrivateTrainer")
        finally:
            self.is_training = False

    def check_mined_samples_threshold(self, threshold: int = 500) -> bool:
        """检查挖掘样本是否达到精调阈值"""
        sample_dir = "mined_samples"
        if not os.path.exists(sample_dir):
            return False
            
        count = len([f for f in os.listdir(sample_dir) if f.endswith(('.jpg', '.png'))])
        return count >= threshold
