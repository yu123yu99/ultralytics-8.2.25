#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
训练快照守护模块
负责训练中断后的自动快照锁定与一致性检查，实现"软着陆"式恢复。
"""

import os
import glob
from pathlib import Path
from typing import Optional, List, Dict, Any
from yolov8.utils.common.standardized_logger import get_logger

logger = get_logger(__name__)

class CheckpointGuardian:
    """
    Checkpoint 管理器
    用于自动锁定训练崩溃后的最后可用状态。
    """

    @staticmethod
    def get_latest_checkpoint(project_dir: str, name: str) -> Optional[str]:
        """
        在指定项目目录下查找最新的权重文件
        
        Args:
            project_dir: 实验保存根目录 (如 runs/detect)
            name: 实验名称 (如 train)
            
        Returns:
            str: last.pt 的绝对路径，如果不存在则返回 None
        """
        search_path = (Path(project_dir) / name, "weights", "last.pt")
        if os.path.exists(search_path):
            return os.path.abspath(search_path)
        
        # 如果标准路径不存在，尝试模糊搜索
        pattern = (Path(project_dir) / name, "weights", "*.pt")
        files = glob.glob(pattern)
        if not files:
            return None
        
        # 按修改时间排序，取最新的
        latest_file = max(files, key=os.path.getmtime)
        return os.path.abspath(latest_file)

    @staticmethod
    def validate_checkpoint(ckpt_path: str) -> bool:
        """
        验证权重文件是否损坏（尝试轻量级加载）
        """
        try:
            from yolov8.utils.security import safe_torch_load
            # 只加载元数据，不加载张量以保证速度
            ckpt = safe_torch_load(ckpt_path, map_location="cpu", weights_only=False)
            return "epoch" in ckpt or "model" in ckpt
        except Exception as e:
            logger.warning(f"[Guardian] Checkpoint {ckpt_path} 校验失败: {e}")
            return False

    @staticmethod
    def suggest_resume(config_path: str) -> Dict[str, Any]:
        """
        基于当前配置文件，智能建议是否恢复训练
        
        Returns:
            Dict: {
                "can_resume": bool,
                "ckpt_path": str,
                "epoch": int,
                "reason": str
            }
        """
        try:
            from yolov8.utils.config import ConfigManager
            cfg = ConfigManager(config_path)
            
            project = cfg.get("model.project", default="runs/detect")
            name = cfg.get("training.name", default="train")
            
            ckpt = CheckpointGuardian.get_latest_checkpoint(project, name)
            if ckpt and CheckpointGuardian.validate_checkpoint(ckpt):
                from yolov8.utils.security import safe_torch_load
                data = safe_torch_load(ckpt, map_location="cpu", weights_only=False)
                epoch = data.get("epoch", -1)
                
                return {
                    "can_resume": True,
                    "ckpt_path": ckpt,
                    "epoch": epoch + 1,
                    "reason": f"检测到实验 '{name}' 中断于第 {epoch} 轮，建议恢复。"
                }
        except Exception as e:
            logger.debug(f"建议恢复失败: {e}")
            
        return {"can_resume": False, "ckpt_path": None, "epoch": 0, "reason": "未发现可恢复的快照"}

if __name__ == "__main__":
    # 简单测试
    res = CheckpointGuardian.suggest_resume("yolov8/config.yaml")
    print(f"Resume Suggestion: {res}")
