#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据集语义嵌入可视化模块 (EmbeddingVisualizer)
利用 CNN 特征提取、UMAP/t-SNE 降维，将数据集图片分布可视化为 2D 散点，
并自动识别离群点（异常样本）。
所有参数从 config.yaml 读取，禁止在本文件硬编码。
"""

import logging
import os
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def _extract_features_batch(image_paths: List[str], img_size: int = 64) -> np.ndarray:
    """
    使用简易 CNN-like 特征（HOG 描述子）批量提取图像嵌入向量。
    若项目中已安装 torch，则升级为 ResNet18 主干提取更高质量嵌入。
    """
    if not image_paths:
        return np.zeros((0, 0), dtype=np.float32)

    features = []
    for p in image_paths:
        try:
            img = cv2.imread(p)
            if img is None:
                features.append(np.zeros(512, dtype=np.float32))
                continue
            img = cv2.resize(img, (img_size, img_size))
            img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            # HOG 特征 —— 快速通用特征，无需 GPU
            win_size = (img_size, img_size)
            cell_size = (8, 8)
            block_size = (16, 16)
            block_stride = (8, 8)
            num_bins = 9
            hog = cv2.HOGDescriptor(win_size, block_size, block_stride, cell_size, num_bins)
            feat = hog.compute(img_gray).flatten()
            features.append(feat.astype(np.float32))
        except Exception as e:
            logger.warning(f"特征提取失败 {p}: {e}")
            features.append(np.zeros(512, dtype=np.float32))

    # 对齐维度
    max_len = max((len(f) for f in features), default=0)
    if max_len <= 0:
        return np.zeros((len(image_paths), 0), dtype=np.float32)
    padded = [np.concatenate([f, np.zeros(max_len - len(f), dtype=np.float32)]) for f in features]
    return np.array(padded, dtype=np.float32)


def _try_torch_features(image_paths: List[str], cfg: Any) -> Optional[np.ndarray]:
    """
    若已安装 torch/torchvision，使用 ResNet18 提取更高质量的嵌入。
    """
    try:
        import torch
        import torchvision.transforms as T
        from torchvision.models import resnet18, ResNet18_Weights
        from PIL import Image

        device = "cuda" if torch.cuda.is_available() else "cpu"
        weights = ResNet18_Weights.DEFAULT
        model = resnet18(weights=weights)
        model.fc = torch.nn.Identity()
        model.eval().to(device)

        transform = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        feats = []
        try:
            bs = max(1, int(cfg.get("data.augmentation.multiplier", 8)))
        except Exception:
            bs = 8
        with torch.no_grad():
            for i in range(0, len(image_paths), bs):
                batch_paths = image_paths[i:i+bs]
                tensors = []
                for p in batch_paths:
                    try:
                        img = Image.open(p).convert("RGB")
                        tensors.append(transform(img))
                    except Exception:
                        tensors.append(torch.zeros(3, 224, 224))
                batch = torch.stack(tensors).to(device)
                out = model(batch).cpu().numpy()
                feats.append(out)
        return np.concatenate(feats, axis=0).astype(np.float32)
    except Exception:
        return None


def reduce_to_2d(features: np.ndarray, method: str = "umap") -> np.ndarray:
    """
    将高维特征向量降至 2D。优先使用 UMAP（效果好），回退到 t-SNE，最后回退到 PCA。
    """
    # 标准化
    features = np.asarray(features, dtype=np.float32)
    if features.ndim == 1:
        features = features.reshape(1, -1)
    if features.size == 0:
        return np.zeros((features.shape[0] if features.ndim else 0, 2), dtype=np.float32)
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    if features.shape[0] <= 1 or features.shape[1] == 0:
        return np.zeros((features.shape[0], 2), dtype=np.float32)

    mean = features.mean(axis=0, keepdims=True)
    std = features.std(axis=0, keepdims=True) + 1e-8
    features = (features - mean) / std

    if method == "umap":
        try:
            import umap
            reducer = umap.UMAP(n_components=2, random_state=42, verbose=False)
            return reducer.fit_transform(features)
        except Exception as exc:
            logger.info("umap-learn unavailable; falling back to t-SNE: %s", exc)
            method = "tsne"

    if method == "tsne":
        try:
            from sklearn.manifold import TSNE
            n = min(len(features), 1000)
            perplexity = min(30, n - 1)
            if perplexity <= 0:
                return np.zeros((n, 2), dtype=np.float32)
            reducer = TSNE(n_components=2, perplexity=perplexity, random_state=42)
            return reducer.fit_transform(features[:n])
        except Exception as exc:
            logger.info("t-SNE unavailable; falling back to PCA: %s", exc)
            method = "pca"

    # PCA fallback (always available via numpy)
    centered = features - features.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    proj = centered @ vh[:2].T
    if proj.ndim == 1:
        proj = proj.reshape(-1, 1)
    if proj.shape[1] < 2:
        proj = np.pad(proj, ((0, 0), (0, 2 - proj.shape[1])), mode="constant")
    return proj[:, :2].astype(np.float32)


def detect_outliers(embeddings_2d: np.ndarray, contamination: float = 0.05) -> np.ndarray:
    """
    基于 LocalOutlierFactor 或简单距离法检测离群点，返回布尔数组（True=离群）。
    """
    embeddings_2d = np.asarray(embeddings_2d, dtype=np.float32)
    if embeddings_2d.ndim == 1:
        embeddings_2d = embeddings_2d.reshape(-1, 1)
    if embeddings_2d.shape[0] < 3:
        return np.zeros((embeddings_2d.shape[0],), dtype=bool)
    try:
        contamination = float(contamination)
    except (TypeError, ValueError):
        contamination = 0.05
    if not np.isfinite(contamination):
        contamination = 0.05
    contamination = max(1e-6, min(0.5, contamination))

    try:
        from sklearn.neighbors import LocalOutlierFactor
        lof = LocalOutlierFactor(n_neighbors=min(20, len(embeddings_2d) - 1),
                                  contamination=contamination)
        preds = lof.fit_predict(embeddings_2d)
        return preds == -1
    except Exception:
        # 简版：欧氏距离超过均值+2σ
        center = embeddings_2d.mean(axis=0)
        dists = np.linalg.norm(embeddings_2d - center, axis=1)
        threshold = dists.mean() + 2 * dists.std()
        return dists > threshold


class EmbeddingVisualizer:
    """
    数据集语义嵌入可视化器。
    提供特征提取、降维、离群点检测和结果导出三步流程。
    """

    def __init__(self, images_dir: str, cfg: Any = None):
        from yolov8.utils.config_manager import ConfigManager
        self.images_dir = Path(images_dir)
        self.cfg = cfg or ConfigManager()
        self.logger = logging.getLogger(self.__class__.__name__)

    def run(self, method: str = "umap") -> Dict[str, Any]:
        """
        执行完整的嵌入可视化流程。

        Returns:
            dict 包含:
              - image_paths: List[str]
              - embeddings_2d: np.ndarray shape (N, 2)
              - outlier_mask: np.ndarray of bool
        """
        valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        if not self.images_dir.exists() or not self.images_dir.is_dir():
            return {"image_paths": [], "embeddings_2d": [], "outlier_mask": []}
        image_paths = sorted(
            [str(p) for p in self.images_dir.iterdir()
             if p.is_file() and p.suffix.lower() in valid_exts]
        )

        if not image_paths:
            return {"image_paths": [], "embeddings_2d": [], "outlier_mask": []}

        self.logger.info(f"开始提取 {len(image_paths)} 张图片的嵌入向量…")

        features = _try_torch_features(image_paths, self.cfg)
        if features is None:
            self.logger.info("使用 HOG 描述子提取特征")
            features = _extract_features_batch(image_paths)

        self.logger.info(f"特征形状: {features.shape}，开始 {method.upper()} 降维…")
        embeddings_2d = reduce_to_2d(features, method=method)[:len(image_paths)]

        outlier_mask = detect_outliers(embeddings_2d)
        n_outliers = outlier_mask.sum()
        self.logger.info(f"降维完成，检测到 {n_outliers} 个离群点")

        return {
            "image_paths": image_paths,
            "embeddings_2d": embeddings_2d.tolist(),
            "outlier_mask": outlier_mask.tolist(),
        }
