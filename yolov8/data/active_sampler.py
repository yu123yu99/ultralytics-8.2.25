#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
主动学习采样器 (ActiveSampler)
自动从未标注/新采集图片中挑出"最有价值"的难样本，
通过不确定性采样（uncertainty）和多样性采样（diversity）两种策略实现。
所有配置从 config.yaml 读取，禁止硬编码。
"""

import logging
import os
import math
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import cv2
import numpy as np

from yolov8.utils.inference_config import get_inference_model_path

logger = logging.getLogger(__name__)


class ActiveSampler:
    """
    主动学习采样器。

    提供两种核心采样策略：
    1. **不确定性采样 (Uncertainty Sampling)**：
       用当前模型对候选图片推理，优先选取置信度在 [conf_low, conf_high] 之间的"难样本"，
       避免挑选置信度极高（已学好）或极低（噪声）的样本。

    2. **多样性采样 (Diversity Sampling)**：
       计算候选图片在特征空间的分布密度，
       优先选取与现有标注集分布差距最大的样本，补充数据集稀疏区域。
    """

    def __init__(self, images_dir: str, cfg: Any = None):
        from yolov8.utils.config_manager import ConfigManager
        self.images_dir = Path(images_dir)
        self.cfg = cfg or ConfigManager()
        self.logger = logging.getLogger(self.__class__.__name__)

    @staticmethod
    def _normalize_budget(budget: int) -> int:
        try:
            value = float(budget)
        except (OverflowError, TypeError, ValueError):
            return 0
        if not math.isfinite(value):
            return 0
        value = int(value)
        return max(0, value)

    @staticmethod
    def _finite_conf(value: Any, default: float) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return default
        return number if math.isfinite(number) else default

    def _candidate_image_paths(self) -> List[Path]:
        valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        if not self.images_dir.exists() or not self.images_dir.is_dir():
            return []
        return sorted([
            p for p in self.images_dir.iterdir()
            if p.is_file() and p.suffix.lower() in valid_exts
        ])

    @staticmethod
    def _empty_result(strategy: str, score_key: str = "scores") -> Dict[str, Any]:
        return {"sampled_paths": [], score_key: [], "strategy": strategy}

    def uncertainty_sampling(
        self,
        budget: int = 50,
        conf_low: Optional[float] = None,
        conf_high: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        不确定性采样：使用当前训练好的 YOLO 模型对候选图片做推理，
        挑选平均置信度落在 [conf_low, conf_high] 区间内的图片。

        Args:
            budget:     最多返回多少张
            conf_low:   置信度下界（None 则从 config 读取，默认 0.2）
            conf_high:  置信度上界（None 则从 config 读取，默认 0.6）

        Returns:
            dict 包含 sampled_paths: List[str], scores: List[float]
        """
        budget = self._normalize_budget(budget)
        if budget <= 0:
            return self._empty_result("uncertainty")

        base_conf = self._finite_conf(self.cfg.get("prediction.conf", 0.35), 0.35)
        conf_low = self._finite_conf(conf_low, base_conf * 0.6) if conf_low is not None else base_conf * 0.6
        conf_high = self._finite_conf(conf_high, base_conf * 1.8) if conf_high is not None else base_conf * 1.8
        conf_high = min(conf_high, 0.85)
        conf_low = max(0.0, min(conf_low, 1.0))
        conf_high = max(0.0, min(conf_high, 1.0))
        if conf_low > conf_high:
            conf_low, conf_high = conf_high, conf_low

        model_path = str(get_inference_model_path(self.cfg))

        candidate_paths = self._candidate_image_paths()

        if not candidate_paths:
            return self._empty_result("uncertainty")

        try:
            from ultralytics import YOLO
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"模型文件不存在: {model_path}")
            model = YOLO(model_path)
        except Exception as e:
            self.logger.warning(f"无法加载 YOLO 模型 ({e})，改用随机采样")
            sampled = np.random.choice(len(candidate_paths), min(budget, len(candidate_paths)), replace=False)
            return {
                "sampled_paths": [str(candidate_paths[i]) for i in sampled],
                "scores": [0.5] * len(sampled),
                "strategy": "random_fallback",
            }

        scores = []
        for p in candidate_paths:
            try:
                results = model.predict(str(p), verbose=False)
                if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                    confs = results[0].boxes.conf.cpu().numpy()
                    avg_conf = float(confs.mean())
                else:
                    avg_conf = 0.0
            except Exception:
                avg_conf = 0.0
            scores.append(avg_conf)

        # 选取落在不确定区间内的样本
        uncertain_indices = [
            i for i, s in enumerate(scores)
            if conf_low <= s <= conf_high
        ]

        # 按距离中心置信度排序（最模糊的优先）
        mid = (conf_low + conf_high) / 2.0
        uncertain_indices.sort(key=lambda i: abs(scores[i] - mid))

        selected = uncertain_indices[:budget]
        if len(selected) < budget:
            # 补充其他样本，按置信度升序补齐（低置信度样本价值更高）
            remaining = [i for i in range(len(candidate_paths)) if i not in selected]
            remaining.sort(key=lambda i: scores[i])
            selected += remaining[:budget - len(selected)]

        return {
            "sampled_paths": [str(candidate_paths[i]) for i in selected],
            "scores": [scores[i] for i in selected],
            "strategy": "uncertainty",
            "conf_range": (conf_low, conf_high),
        }

    def diversity_sampling(
        self,
        labeled_images_dir: Optional[str] = None,
        budget: int = 50,
    ) -> Dict[str, Any]:
        """
        多样性采样：计算候选集与已标注集的特征距离，
        选出在特征空间中距离已有样本最远的候选。

        Args:
            labeled_images_dir: 已标注图像目录（参考分布基准）
            budget:             最多返回多少张

        Returns:
            dict 包含 sampled_paths: List[str], diversity_scores: List[float]
        """
        budget = self._normalize_budget(budget)
        if budget <= 0:
            return self._empty_result("diversity", score_key="diversity_scores")

        valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

        def _get_features(paths: List[Path]) -> np.ndarray:
            feats = []
            for p in paths:
                img = cv2.imread(str(p))
                if img is None:
                    feats.append(np.zeros(32 * 32 * 3, dtype=np.float32))
                    continue
                resized = cv2.resize(img, (32, 32)).flatten().astype(np.float32)
                resized /= (resized.std() + 1e-8)
                feats.append(resized)
            return np.array(feats, dtype=np.float32) if feats else np.zeros((0, 32 * 32 * 3))

        candidates = self._candidate_image_paths()

        if not candidates:
            return self._empty_result("diversity", score_key="diversity_scores")

        cand_feats = _get_features(candidates)

        labeled_root = Path(labeled_images_dir) if labeled_images_dir else None
        if labeled_root and labeled_root.is_dir():
            labeled_paths = sorted([
                p for p in labeled_root.iterdir()
                if p.is_file() and p.suffix.lower() in valid_exts
            ])
            labeled_feats = _get_features(labeled_paths)
        else:
            labeled_feats = np.zeros((0, cand_feats.shape[1]))

        if len(labeled_feats) == 0:
            # 没有参考集，使用 MaxMin 贪婪覆盖
            selected_indices: List[int] = [0]
            for _ in range(min(budget - 1, len(candidates) - 1)):
                selected_feats = cand_feats[selected_indices]
                min_dists = np.min(
                    np.linalg.norm(cand_feats[:, None, :] - selected_feats[None, :, :], axis=2),
                    axis=1
                )
                min_dists[selected_indices] = -1
                selected_indices.append(int(np.argmax(min_dists)))
        else:
            # 有参考集：对每个候选计算到已标注集的最小距离
            dists = []
            for feat in cand_feats:
                d = np.linalg.norm(labeled_feats - feat[None, :], axis=1)
                dists.append(float(d.min()) if len(d) > 0 else 0.0)
            selected_indices = sorted(range(len(dists)), key=lambda i: dists[i], reverse=True)[:budget]

        div_scores = [float(np.linalg.norm(cand_feats[i])) for i in selected_indices]

        return {
            "sampled_paths": [str(candidates[i]) for i in selected_indices],
            "diversity_scores": div_scores,
            "strategy": "diversity",
        }
