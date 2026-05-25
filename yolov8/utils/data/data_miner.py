#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
智能数据挖掘引擎 (Smart Data Miner)
负责相似度抽帧与难例 (Hard Examples) 挖掘。
"""

import os
import cv2
import numpy as np
from pathlib import Path


class DataMiner:
    """数据挖掘与采样器"""

    def __init__(self, output_dir: str = "datasets/mined_data"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.last_frame_feat = None
        print(f"✓ 数据挖掘引擎已就绪，输出目录: {output_dir}")

    def is_redundant(self, frame: np.ndarray, threshold: float = 0.98) -> bool:
        """基于直方图相似度检查帧是否冗余"""
        # 缩小尺寸加快计算
        small_frame = cv2.resize(frame, (64, 64))
        hist = cv2.calcHist([small_frame], [0], None, [256], [0, 256])
        cv2.normalize(hist, hist)

        if self.last_frame_feat is None:
            self.last_frame_feat = hist
            return False

        similarity = cv2.compareHist(self.last_frame_feat, hist, cv2.HISTCMP_CORREL)
        self.last_frame_feat = hist

        return similarity > threshold

    def is_hard_example(self, results, conf_range: tuple = (0.3, 0.6)) -> bool:
        """检查当前帧是否包含“难例”（置信度在中间地带的目标）"""
        if results.boxes is None or len(results.boxes) == 0:
            return False

        confs = results.boxes.conf.cpu().numpy()
        # 如果存在置信度在 [0.3, 0.6] 之间的框，认为模型对此帧存疑
        hard_count = np.sum((confs >= conf_range[0]) & (confs <= conf_range[1]))

        return hard_count > 0

    def save_mining_result(self, frame: np.ndarray, prefix: str = "hard"):
        """保存挖掘出的样本"""
        import time

        timestamp = int(time.time() * 1000)
        save_path = self.output_dir / f"{prefix}_{timestamp}.jpg"
        cv2.imwrite(str(save_path), frame)
        return save_path


def example_usage():
    miner = DataMiner()
    cap = cv2.VideoCapture("test.mp4")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # 1. 剔除冗余（相似帧不处理）
        if miner.is_redundant(frame):
            continue

        # 2. 假设这里有模型推理结果
        # if miner.is_hard_example(results):
        #    miner.save_mining_result(frame)
