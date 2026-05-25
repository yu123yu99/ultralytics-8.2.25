#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
训练管理器 (Trainer Manager)
负责处理训练前的业务逻辑、断点检测及恢复策略。
"""

from pathlib import Path
from typing import Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)

class TrainerManager:
    """训练业务中枢"""
    
    def __init__(self, output_root: str = "runs/train"):
        self.output_root = Path(output_root)
        self._last_ui_update = 0
        self._ui_update_interval = 0.1  # 100ms 截流间隔 (10Hz)

    def should_update_ui(self) -> bool:
        """UI 更新频率限制 (截流)"""
        import time
        now = time.time()
        if now - self._last_ui_update > self._ui_update_interval:
            self._last_ui_update = now
            return True
        return False

    def find_last_checkpoint(self) -> Optional[str]:
        """获取最近一次训练的检查点路径"""
        checkpoint_path = self.output_root / "weights" / "last.pt"
        if checkpoint_path.exists():
            return str(checkpoint_path)
        return None

    def prepare_training_args(self, base_config: Dict[str, Any], model_path: str, is_resume: bool = False) -> Dict[str, Any]:
        """构建最终传递给引擎的训练参数"""
        args = base_config.copy()
        args["model"] = model_path
        if is_resume:
            args["resume"] = True
        return args

    @staticmethod
    def get_v26_recommendation(task: str = "detect") -> Dict[str, Any]:
        """获取 YOLOv26 的架构调优建议"""
        try:
            from yolov8.utils.v26_finetune_helper import V26FinetuneHelper
            return V26FinetuneHelper.get_attention_recommendation(task)
        except ImportError:
            return {
                "combination_type": "None",
                "modules": [],
                "description": "未检测到 YOLOv26 专属优化插件"
            }

trainer_manager = TrainerManager()
