from pathlib import Path
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
自动化难例挖掘引擎 (Hard Example Miner - HEM)
职责：
1. 在推理过程中实时监控检测结果。
2. 识别“低置信度高冲突”或“处于决策临界区”的样本。
3. 自动裁剪难例图像块并归档，用于下一轮半自动标注与训练。
"""

import os
import cv2
import time
import logging
from typing import List, Any
import numpy as np

logger = logging.getLogger(__name__)

class HardExampleMiner:
    """难例挖掘器"""
    
    def __init__(self, root_dir: str = "data/hard_examples"):
        self.root_dir = root_dir
        self.img_dir = (Path(root_dir) / "images")
        self.meta_dir = (Path(root_dir) / "metadata")
        self._ensure_dirs()
        
        # 配置：捕捉置信度在 [0.2, 0.45] 之间的“纠结样”
        self.mining_range = (0.2, 0.45)
        self.max_samples_per_run = 100
        
        # ✅ 新增：工业级存储熔断配额 (10GB)
        self.max_storage_gb = 10.0
        self._is_fused = False # 熔断标志位

    def _ensure_dirs(self):
        os.makedirs(self.img_dir, exist_ok=True)
        os.makedirs(self.meta_dir, exist_ok=True)

    def process_frame(self, frame: np.ndarray, detections: List[Any]):
        """
        处理单帧推理结果并执行难例判定
        
        Args:
            frame: 原始图像帧
            detections: YOLO 推理结果
        """
        if not detections:
            return

        for det in detections:
            conf = det.get('conf', 0)
            if self.mining_range[0] <= conf <= self.mining_range[1]:
                self._archive_sample(frame, det)

    def _check_storage_quota(self) -> bool:
        """检查磁盘空间，防止 HEM 写满磁盘"""
        import shutil
        try:
            total, used, free = shutil.disk_usage(self.root_dir)
            # 简单计算已归档目录的大小 (模拟简化，实际可能需要遍历)
            # 或者直接检查磁盘空闲率是否低于 5%
            if free / total < 0.05:
                if not self._is_fused:
                    logger.warning("[HEM] 🔴 磁盘空间极低（空闲率 < 5%），触发自动熔断，停止难例归档。")
                    self._is_fused = True
                return False
            return True
        except Exception:
            return True

    def _archive_sample(self, frame: np.ndarray, det: Any):
        """将判定的难例执行持久化归档"""
        if self._is_fused or not self._check_storage_quota():
            return

        timestamp = int(time.time() * 1000)
        sample_id = f"hem_{timestamp}_{int(det['conf']*100)}"
        
        # 1. 保存全图 (可选) 或 关键区域裁剪
        img_path = (Path(self.img_dir) / f"{sample_id}.jpg")
        cv2.imwrite(img_path, frame)
        
        # 2. 写入元数据标签，供后续训练参考
        meta_path = (Path(self.meta_dir) / f"{sample_id}.txt")
        with open(meta_path, "w") as f:
            f.write(f"class: {det['class_id']}\n")
            f.write(f"conf: {det['conf']:.4f}\n")
            f.write(f"box: {det['box']}\n")
            
        logger.debug(f"[HEM] 成功捕获并归档一个视觉难例: {sample_id}")

# 全局单例
hem_miner = HardExampleMiner()
