#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据集语义去重模块 (Deduplicator)
利用图像感知哈希（pHash）和余弦相似度自动识别重复/近似重复图像。
所有配置从 config.yaml 读取，禁止硬编码。
"""

import hashlib
import logging
import os
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def _phash(img_bgr: np.ndarray, hash_size: int = 8) -> int:
    """计算图像感知哈希（pHash）"""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (hash_size * 4, hash_size * 4))
    dct = cv2.dct(resized.astype(np.float32))
    dct_low = dct[:hash_size, :hash_size]
    median = np.median(dct_low)
    bits = (dct_low > median).flatten()
    # 将 bit 数组转换为整数
    hash_int = 0
    for bit in bits:
        hash_int = (hash_int << 1) | int(bit)
    return hash_int


def _hamming_distance(h1: int, h2: int, bits: int = 64) -> int:
    """汉明距离"""
    xor = h1 ^ h2
    dist = 0
    while xor:
        dist += xor & 1
        xor >>= 1
    return dist


def _cosine_sim(v1: np.ndarray, v2: np.ndarray) -> float:
    """余弦相似度"""
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-8 or n2 < 1e-8:
        return 0.0
    return float(np.dot(v1, v2) / (n1 * n2))


def _thumbnail_feature(img_bgr: np.ndarray, size: int = 32) -> np.ndarray:
    """缩略图展平特征，用于余弦相似度比较"""
    resized = cv2.resize(img_bgr, (size, size))
    return resized.flatten().astype(np.float32)


class Deduplicator:
    """
    数据集图像去重器。

    两阶段策略：
    1. pHash 初筛（速度快，精度适中）
    2. 余弦相似度精确判断（只对 pHash 疑似重复对执行）
    """

    def __init__(self, images_dir: str, cfg: Any = None):
        from yolov8.utils.common.env_config import get_config_manager
        self.images_dir = Path(images_dir)
        self.cfg = cfg or get_config_manager()
        self.logger = logging.getLogger(self.__class__.__name__)

    def find_duplicates(
        self,
        phash_threshold: Optional[int] = None,
        cosine_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        查找重复图像。

        Args:
            phash_threshold:  两图 pHash 汉明距离 ≤ 此值认为可能重复（默认由配置决定，满分 64）
            cosine_threshold: 余弦相似度 ≥ 此值确认重复（默认由配置决定）

        Returns:
            dict 包含:
              - duplicate_groups: List[List[str]]  每组是一批重复图片路径
              - total_duplicates: int
              - suggested_remove: List[str]  每组除第一张外建议删除的列表
        """
        phash_threshold = int(
            self.cfg.get("data.deduplicate.phash_threshold")
            if phash_threshold is None else phash_threshold
        )
        cosine_threshold = float(
            self.cfg.get("data.deduplicate.cosine_threshold")
            if cosine_threshold is None else cosine_threshold
        )
        valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        image_paths = sorted([
            p for p in self.images_dir.iterdir()
            if p.suffix.lower() in valid_exts
        ])

        if not image_paths:
            return {"duplicate_groups": [], "total_duplicates": 0, "suggested_remove": []}

        self.logger.info(f"开始对 {len(image_paths)} 张图片进行去重检测…")

        # ── Stage 1: pHash 提取 ───────────────────────────────
        hashes = []
        thumbnails = []
        valid_paths = []
        for p in image_paths:
            img = cv2.imread(str(p))
            if img is None:
                continue
            hashes.append(_phash(img))
            thumbnails.append(_thumbnail_feature(img))
            valid_paths.append(p)

        n = len(valid_paths)
        self.logger.info(f"完成 pHash 提取（{n} 张有效图片）")

        # ── Stage 2: 构建候选重复对（pHash 初筛）─────────────
        candidate_pairs: List[Tuple[int, int]] = []
        for i in range(n):
            for j in range(i + 1, n):
                if _hamming_distance(hashes[i], hashes[j]) <= phash_threshold:
                    candidate_pairs.append((i, j))

        self.logger.info(f"pHash 初筛得到 {len(candidate_pairs)} 对候选重复")

        # ── Stage 3: 余弦相似度精确判断 ──────────────────────
        confirmed_pairs: List[Tuple[int, int]] = []
        for i, j in candidate_pairs:
            sim = _cosine_sim(thumbnails[i], thumbnails[j])
            if sim >= cosine_threshold:
                confirmed_pairs.append((i, j))

        # ── Stage 4: 并查集合并重复图组 ──────────────────────
        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x: int, y: int) -> None:
            px, py = find(x), find(y)
            if px != py:
                parent[px] = py

        for i, j in confirmed_pairs:
            union(i, j)

        # 按 root 收集组
        groups: Dict[int, List[str]] = {}
        for idx, path in enumerate(valid_paths):
            root = find(idx)
            groups.setdefault(root, []).append(str(path))

        duplicate_groups = [g for g in groups.values() if len(g) > 1]
        suggested_remove = [path for g in duplicate_groups for path in g[1:]]
        total_duplicates = len(suggested_remove)

        self.logger.info(
            f"去重完成：发现 {len(duplicate_groups)} 组重复，共 {total_duplicates} 张可删除"
        )

        return {
            "duplicate_groups": duplicate_groups,
            "total_duplicates": total_duplicates,
            "suggested_remove": suggested_remove,
        }

    def remove_duplicates(
        self,
        suggested_remove: List[str],
        labels_dir: Optional[str] = None,
        dry_run: bool = True,
    ) -> int:
        """
        删除重复图片（以及对应的标签文件）。

        Args:
            suggested_remove: 要删除的图片路径列表
            labels_dir: 标签目录（同步删除对应 .txt 文件）
            dry_run: True 则只打印，不真正删除

        Returns:
            实际删除（或模拟删除）的文件数量
        """
        count = 0
        for img_path in suggested_remove:
            p = Path(img_path)
            if dry_run:
                self.logger.info(f"[DryRun] 将删除: {p.name}")
            else:
                if p.exists():
                    p.unlink()
                    self.logger.info(f"已删除: {p.name}")
                if labels_dir:
                    lbl = Path(labels_dir) / (p.stem + ".txt")
                    if lbl.exists():
                        lbl.unlink()
                        self.logger.info(f"已删除标签: {lbl.name}")
            count += 1
        return count
