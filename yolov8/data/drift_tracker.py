#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
【数据分布漂移与一致性跟踪器 - Backend】
统计并比对两个图像数据集（如 训练集 vs 生产采回集）在色度、亮度及基础元数据上的 KL 散度差异。
如果差异超出阈值，可证明模型正在遭遇 Data Drift (数据漂移)，进而指导重新采样。
"""

import os
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
import logging
import math
from pathlib import Path

logger = logging.getLogger(__name__)

class DriftTracker:
    def __init__(self, bins: Optional[int] = None, cfg: Any = None):
        from yolov8.utils.common.env_config import get_config_manager
        self.cfg = cfg or get_config_manager()
        config_bins = self.cfg.get("data.drift.bins", 64) if self.cfg else 64
        self.bins = self._normalize_bins(bins if bins is not None else config_bins)

    @staticmethod
    def _normalize_bins(bins: int) -> int:
        try:
            value = int(bins)
        except (TypeError, ValueError):
            return 64
        return max(1, min(value, 512))

    @staticmethod
    def _normalize_max_samples(max_samples: int) -> int:
        try:
            value = int(max_samples)
        except (TypeError, ValueError):
            return 2000
        return max(1, value)

    @staticmethod
    def _as_probability_distribution(values):
        arr = np.asarray(values, dtype=np.float64).reshape(-1)
        if arr.size == 0:
            raise ValueError("distribution must not be empty")
        if not np.all(np.isfinite(arr)):
            raise ValueError("distribution contains non-finite values")
        arr = np.maximum(arr, 0.0)
        total = float(arr.sum())
        if not math.isfinite(total) or total <= 0.0:
            raise ValueError("distribution sum must be positive")
        return arr / total
        
    def _calc_hist_features(self, img_path: str):
        """读取单张图并计算其 HSV 色彩空间的归一化一维直方图特征连接"""
        img = cv2.imread(str(img_path))
        if img is None:
            return None
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        
        # 计算 H, S, V 三个通道的直方图
        hist_h = cv2.calcHist([hsv], [0], None, [self.bins], [0, 180])
        hist_s = cv2.calcHist([hsv], [1], None, [self.bins], [0, 256])
        hist_v = cv2.calcHist([hsv], [2], None, [self.bins], [0, 256])
        
        # 归一化并打平拼接
        cv2.normalize(hist_h, hist_h, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
        cv2.normalize(hist_s, hist_s, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
        cv2.normalize(hist_v, hist_v, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
        
        concat_hist = np.concatenate((hist_h, hist_s, hist_v)).flatten()
        return concat_hist

    def analyze_distribution(self, dir_path: str, max_samples: Optional[int] = None):
        """对指定目录下的图片进行抽样并提取整体分布特征"""
        p = Path(dir_path)
        config_max_samples = 2000
        if self.cfg:
            config_max_samples = int(self.cfg.get("data.drift.max_samples", 2000))
        max_samples = self._normalize_max_samples(max_samples if max_samples is not None else config_max_samples)
        valid_exts = {".jpg", ".png", ".jpeg", ".bmp"}
        files = [f for f in p.glob("**/*") if f.is_file() and f.suffix.lower() in valid_exts]
        
        if not files:
            raise ValueError(f"目录 {dir_path} 中没有找到支持的图像。")
            
        if len(files) > max_samples:
            # 随机抽样以加速统计
            np.random.seed(42)
            files = np.random.choice(files, max_samples, replace=False)
            
        logger.info(f"[DriftTracker] 开始分析 {dir_path} 的数据分布特征，采样 {len(files)} 张...")
        
        hists = []
        for f in files:
            h = self._calc_hist_features(f)
            if h is not None:
                hists.append(h)
                
        if not hists:
            raise ValueError("所有抽取图片均无法被 CV2 读取。")
            
        # 平均融合得到该数据集的宏观特征表征
        mean_hist = np.mean(np.array(hists), axis=0)
        
        # 为了 KL 散度，需要变成标准的概率分布 (和为1且不能有绝对的0)
        mean_hist += 1e-10 
        prob_dist = mean_hist / np.sum(mean_hist)
        
        return prob_dist
        
    def calculate_kl_divergence(self, p, q):
        """计算 KL 散度 D_KL(P || Q)"""
        p_dist = self._as_probability_distribution(p)
        q_dist = self._as_probability_distribution(q)
        if p_dist.shape != q_dist.shape:
            raise ValueError("distributions must have the same shape")
        eps = np.finfo(np.float64).eps
        p_safe = np.maximum(p_dist, eps)
        q_safe = np.maximum(q_dist, eps)
        return float(np.sum(p_safe * np.log(p_safe / q_safe)))

    def compare_directories(self, source_dir: str, target_dir: str):
        """比较目标域较之源域的漂移程度"""
        p_dist = self.analyze_distribution(source_dir)
        q_dist = self.analyze_distribution(target_dir)
        
        kl_div = self.calculate_kl_divergence(p_dist, q_dist)
        
        severe_threshold = 0.8
        moderate_threshold = 0.35
        if self.cfg:
            severe_threshold = float(self.cfg.get("data.drift.severe_threshold", 0.8))
            moderate_threshold = float(self.cfg.get("data.drift.moderate_threshold", 0.35))
            
        drift_level = "正常 (Normal)"
        if kl_div > severe_threshold:
            drift_level = "剧烈漂移 (Severe Drift) - 模型可能失效！"
        elif kl_div > moderate_threshold:
            drift_level = "中度警报 (Moderate Drift) - 建议混入微调"
            
        return {
            "source": source_dir,
            "target": target_dir,
            "kl_divergence": float(kl_div),
            "drift_assessment": drift_level
        }
