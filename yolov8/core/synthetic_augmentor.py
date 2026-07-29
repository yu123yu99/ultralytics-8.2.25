#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolov8/core/synthetic_augmentor.py — 合成数据增强器

职责：
  - 对 mined_samples/（难例挖掘库）中累积的图像进行自动化数据增强合成
  - 基于 Albumentations 生成旋转/翻转/色彩抖动/噪声/遮挡等变体
  - 合成图像 + 对应标注（YOLO 格式 .txt）一并写出，供 IncrementalTrainer 直接消费
  - 支持"策略组合"配置：轻度/中度/激进 三种预设，均从 config.yaml 读取
  - 全程无 GPU 依赖，纯 CPU Albumentations 变换管道

使用场景（替代 Isaac Sim 仿真数据）::

  当某类缺陷样本极稀少（如"高空坠落"、"烟雾遮挡安全帽"），
  无法等待真实数据积累时，由本模块对现有少量难例样本进行 N 倍合成扩充，
  使 IncrementalTrainer 得到足够数量的训练数据。

使用示例::

    aug = SyntheticAugmentor.instance()
    result = aug.augment_mined_samples(
        source_dir="yolov8/mined_samples/no_helmet/",
        output_dir="yolov8/data/augmented/no_helmet/",
        copies_per_image=10,
        strategy="moderate",
    )
    print(result)  # {"generated": 250, "source_count": 25, "output_dir": "..."}

严禁引入任何 Qt/GUI 依赖。
"""
from __future__ import annotations

import logging
import random
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple
from uuid import uuid4

from yolov8.utils.common.filesystem_retry import (
    load_filesystem_retry_settings,
    retry_filesystem_access_error,
)
from yolov8.utils.common.staged_artifact_transaction import (
    StagedArtifactTransaction,
)

logger = logging.getLogger(__name__)

# Albumentations 可选导入
try:
    import albumentations as A
    import cv2

    _AUG_AVAILABLE = True
except ImportError:
    _AUG_AVAILABLE = False
    logger.warning(
        "[SyntheticAugmentor] albumentations / opencv 未安装，"
        "请执行: pip install albumentations opencv-python"
    )


# ── 增强策略预设 ──────────────────────────────────────────────────────────────

def _build_pipeline(strategy: str) -> Any:
    """根据策略名构建 Albumentations 变换管道。"""
    if not _AUG_AVAILABLE:
        return None

    # 公共基础变换（轻度）
    base = [
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.7),
        A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=0.5),
        A.GaussNoise(var_limit=(10, 50), p=0.3),
    ]

    if strategy == "light":
        transforms = base

    elif strategy == "moderate":
        transforms = base + [
            A.Rotate(limit=15, border_mode=cv2.BORDER_CONSTANT, p=0.4),
            A.MotionBlur(blur_limit=5, p=0.2),
            A.RandomShadow(shadow_roi=(0, 0, 1, 0.5), p=0.2),
            A.CLAHE(clip_limit=2.0, p=0.3),
            A.CoarseDropout(max_holes=4, max_height=20, max_width=20, p=0.2),
        ]

    elif strategy == "aggressive":
        transforms = base + [
            A.Rotate(limit=30, border_mode=cv2.BORDER_CONSTANT, p=0.5),
            A.Perspective(scale=(0.02, 0.08), p=0.3),
            A.MotionBlur(blur_limit=9, p=0.4),
            A.RandomFog(fog_coef_lower=0.1, fog_coef_upper=0.3, p=0.2),
            A.RandomShadow(p=0.3),
            A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=0.3),
            A.CoarseDropout(max_holes=8, max_height=40, max_width=40, p=0.3),
            A.ElasticTransform(alpha=30, sigma=5, alpha_affine=5, p=0.15),
        ]

    else:
        logger.warning(f"[SyntheticAugmentor] 未知策略 '{strategy}'，使用 moderate")
        return _build_pipeline("moderate")

    return A.Compose(
        transforms,
        bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"], min_visibility=0.3),
    )


# ── 增强会话结果 ──────────────────────────────────────────────────────────────

@dataclass
class AugmentResult:
    source_dir: str
    output_dir: str
    source_count: int     # 原始难例图像数量
    generated: int        # 成功生成的合成图像数量
    failed: int           # 生成失败数量
    elapsed_sec: float
    strategy: str
    copies_per_image: int

    def to_dict(self) -> dict:
        return {
            "source_dir":      self.source_dir,
            "output_dir":      self.output_dir,
            "source_count":    self.source_count,
            "generated":       self.generated,
            "failed":          self.failed,
            "elapsed_sec":     round(self.elapsed_sec, 2),
            "strategy":        self.strategy,
            "copies_per_image": self.copies_per_image,
        }


# ── 核心增强器 ────────────────────────────────────────────────────────────────

class SyntheticAugmentor:
    """
    基于 Albumentations 的合成数据增强器（线程安全，单例友好）。

    设计原则：
      - 每张原始难例图像生成 copies_per_image 张变体
      - 保留 YOLO 标注文件（.txt），对坐标做对应几何变换
      - 输出目录自动创建，不覆盖已有文件（加时间戳后缀）
    """

    _instance: Optional["SyntheticAugmentor"] = None
    _inst_lock = threading.Lock()

    @classmethod
    def instance(cls, **kwargs) -> "SyntheticAugmentor":
        with cls._inst_lock:
            if cls._instance is None:
                cls._instance = cls(**kwargs)
            return cls._instance

    def __init__(self, cfg=None) -> None:
        self._cfg = cfg
        self._filesystem_retry_settings = load_filesystem_retry_settings(cfg)
        self._running_lock = threading.Lock()
        self._progress_cbs: List[Callable[[int, int], None]] = []
        logger.info(f"[SyntheticAugmentor] 初始化完成（Albumentations {'可用' if _AUG_AVAILABLE else '❌不可用'}）")

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------

    def on_progress(self, cb: Callable[[int, int], None]) -> None:
        """注册进度回调 cb(current, total)（GUI 进度条使用）。"""
        self._progress_cbs.append(cb)

    def augment_mined_samples(
        self,
        source_dir: str,
        output_dir: str,
        copies_per_image: int = 10,
        strategy: str = "moderate",
        image_exts: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp"),
    ) -> AugmentResult:
        """
        对 source_dir 中所有图像进行增强合成，输出到 output_dir。

        Args:
            source_dir:       原始难例图像目录（需包含同名 .txt 标注）
            output_dir:       合成图像输出目录
            copies_per_image: 每张原始图像生成几张变体
            strategy:         增强策略 "light" / "moderate" / "aggressive"
            image_exts:       支持的图像扩展名

        Returns:
            AugmentResult 数据类
        """
        try:
            from yolov8.utils.config import get_config
            cfg = self._cfg or get_config()
        except Exception:
            cfg = None

        def g(key, default):
            if cfg is None:
                return default
            try:
                parts = key.split(".")
                curr = cfg
                for p in parts:
                    if hasattr(curr, "get"):
                        curr = curr.get(p)
                    elif isinstance(curr, dict):
                        curr = curr.get(p)
                    else:
                        curr = None
                        break
                return curr if curr is not None else default
            except Exception:
                return default

        if copies_per_image == 10:
            copies_per_image = int(g("synthetic_augmentor.default_copies", 10))
        if strategy == "moderate":
            strategy = str(g("synthetic_augmentor.default_strategy", "moderate"))

        if not _AUG_AVAILABLE:
            logger.error("[SyntheticAugmentor] 依赖库缺失，无法执行增强")
            return AugmentResult(
                source_dir=source_dir, output_dir=output_dir,
                source_count=0, generated=0, failed=0,
                elapsed_sec=0, strategy=strategy, copies_per_image=copies_per_image,
            )

        src = Path(source_dir)
        dst = Path(output_dir)
        dst.mkdir(parents=True, exist_ok=True)

        images = [f for f in src.iterdir() if f.suffix.lower() in image_exts]
        if not images:
            logger.warning(f"[SyntheticAugmentor] 源目录中无图像: {source_dir}")
            return AugmentResult(
                source_dir=source_dir, output_dir=output_dir,
                source_count=0, generated=0, failed=0,
                elapsed_sec=0, strategy=strategy, copies_per_image=copies_per_image,
            )

        pipeline = _build_pipeline(strategy)
        total_tasks = len(images) * copies_per_image
        generated = 0
        failed = 0
        t0 = time.time()

        logger.info(
            f"[SyntheticAugmentor] 开始增强: {len(images)} 张原图 × {copies_per_image} 倍 "
            f"= {total_tasks} 张目标 | 策略={strategy}"
        )

        for idx, img_path in enumerate(images):
            label_path = img_path.with_suffix(".txt")
            bboxes, class_labels = self._load_labels(label_path)

            try:
                image = cv2.imread(str(img_path))
                if image is None:
                    logger.warning(f"[SyntheticAugmentor] 无法读取图像: {img_path}")
                    failed += copies_per_image
                    continue

                for copy_idx in range(copies_per_image):
                    try:
                        aug_image, aug_bboxes, aug_labels = self._augment_one(
                            pipeline, image, bboxes, class_labels
                        )
                        stem = f"{img_path.stem}_aug_{idx:04d}_{copy_idx:03d}"
                        out_img = dst / f"{stem}.jpg"
                        out_lbl = dst / f"{stem}.txt"
                        if out_img.exists() or out_lbl.exists():
                            stem = f"{stem}_{uuid4().hex[:8]}"
                            out_img = dst / f"{stem}.jpg"
                            out_lbl = dst / f"{stem}.txt"
                        self._save_variant(
                            out_img,
                            out_lbl,
                            aug_image,
                            aug_bboxes,
                            aug_labels,
                        )
                        generated += 1
                    except Exception as exc:
                        logger.debug(f"[SyntheticAugmentor] 变体生成失败: {exc}")
                        failed += 1

                    # 进度回调
                    done = idx * copies_per_image + copy_idx + 1
                    for cb in self._progress_cbs:
                        try:
                            cb(done, total_tasks)
                        except Exception as exc:
                            logger.warning("[SyntheticAugmentor] Progress callback failed: %s", exc)

            except Exception as exc:
                logger.error(f"[SyntheticAugmentor] 处理图像失败 {img_path}: {exc}")
                failed += copies_per_image

        elapsed = time.time() - t0
        result = AugmentResult(
            source_dir=str(src),
            output_dir=str(dst),
            source_count=len(images),
            generated=generated,
            failed=failed,
            elapsed_sec=elapsed,
            strategy=strategy,
            copies_per_image=copies_per_image,
        )
        logger.info(
            f"[SyntheticAugmentor] 增强完成: "
            f"生成={generated} | 失败={failed} | 耗时={elapsed:.1f}s"
        )
        return result

    def augment_async(
        self,
        source_dir: str,
        output_dir: str,
        copies_per_image: int = 10,
        strategy: str = "moderate",
        on_done: Optional[Callable[[AugmentResult], None]] = None,
    ) -> threading.Thread:
        """
        异步版本：在后台线程执行增强（不阻塞 GUI）。

        Args:
            on_done: 完成后的回调函数，接收 AugmentResult
        Returns:
            已启动的后台线程
        """
        def _worker():
            result = self.augment_mined_samples(source_dir, output_dir, copies_per_image, strategy)
            if on_done:
                try:
                    on_done(result)
                except Exception as exc:
                    logger.error(f"[SyntheticAugmentor] on_done 回调异常: {exc}")

        t = threading.Thread(target=_worker, name="SyntheticAugWorker", daemon=True)
        t.start()
        return t

    def generate_data_yaml(
        self,
        augmented_dir: str,
        class_names: List[str],
        val_split: float = 0.1,
    ) -> str:
        """
        为增强后的数据集自动生成 YOLO 格式 data.yaml。

        Args:
            augmented_dir: 增强图像目录
            class_names:   类名列表（如 ["no_helmet", "fire"]）
            val_split:     验证集比例

        Returns:
            生成的 data.yaml 文件路径
        """
        import yaml
        import shutil

        aug_path = Path(augmented_dir)
        images   = list(aug_path.glob("*.jpg")) + list(aug_path.glob("*.png"))
        random.shuffle(images)

        n_val  = max(1, int(len(images) * val_split))
        n_train = len(images) - n_val

        train_dir = aug_path / "train" / "images"
        val_dir   = aug_path / "val"   / "images"
        train_lbl = aug_path / "train" / "labels"
        val_lbl   = aug_path / "val"   / "labels"
        for d in [train_dir, val_dir, train_lbl, val_lbl]:
            d.mkdir(parents=True, exist_ok=True)

        for img in images[:n_train]:
            shutil.copy2(img, train_dir / img.name)
            lbl = img.with_suffix(".txt")
            if lbl.exists():
                shutil.copy2(lbl, train_lbl / lbl.name)

        for img in images[n_train:]:
            shutil.copy2(img, val_dir / img.name)
            lbl = img.with_suffix(".txt")
            if lbl.exists():
                shutil.copy2(lbl, val_lbl / lbl.name)

        yaml_content = {
            "path":  str(aug_path.resolve()),
            "train": "train/images",
            "val":   "val/images",
            "nc":    len(class_names),
            "names": class_names,
        }
        yaml_path = aug_path / "data.yaml"
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(yaml_content, f, allow_unicode=True, default_flow_style=False)

        logger.info(
            f"[SyntheticAugmentor] data.yaml 已生成: {yaml_path} "
            f"(train={n_train}, val={n_val}, classes={len(class_names)})"
        )
        return str(yaml_path)

    # ------------------------------------------------------------------
    # 内部：单次增强
    # ------------------------------------------------------------------

    def _augment_one(
        self,
        pipeline,
        image,
        bboxes: List[List[float]],
        class_labels: List[int],
    ):
        """应用增强管道到单张图像，返回 (aug_image, aug_bboxes, aug_labels)。"""
        # Albumentations 要求 RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        transformed = pipeline(
            image=image_rgb,
            bboxes=bboxes,
            class_labels=class_labels,
        )
        aug_image_rgb = transformed["image"]
        aug_bboxes    = transformed["bboxes"]
        aug_labels    = transformed["class_labels"]

        # 转回 BGR 存储
        aug_image = cv2.cvtColor(aug_image_rgb, cv2.COLOR_RGB2BGR)
        return aug_image, list(aug_bboxes), list(aug_labels)

    def _load_labels(
        self, label_path: Path
    ) -> Tuple[List[List[float]], List[int]]:
        """加载 YOLO 格式标注文件。"""
        bboxes: List[List[float]] = []
        labels: List[int] = []
        if not label_path.exists():
            return bboxes, labels
        try:
            with open(label_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cls_id = int(parts[0])
                    cx, cy, w, h = map(float, parts[1:5])
                    # Albumentations YOLO 格式：[cx, cy, w, h]，全部 0-1
                    bboxes.append([cx, cy, w, h])
                    labels.append(cls_id)
        except Exception as exc:
            logger.debug(f"[SyntheticAugmentor] 标注加载失败 {label_path}: {exc}")
        return bboxes, labels

    def _save_labels(
        self,
        label_path: Path,
        bboxes: List,
        labels: List[int],
    ) -> None:
        """将增强后的标注写出为 YOLO 格式。"""
        if len(labels) != len(bboxes):
            raise ValueError(
                f"label count {len(labels)} does not match bbox count {len(bboxes)}"
            )
        temp_path = label_path.with_name(
            f".{label_path.name}.{uuid4().hex}.tmp"
        )
        try:
            with open(temp_path, "w", encoding="utf-8") as f:
                for cls_id, bbox in zip(labels, bboxes, strict=True):
                    cx, cy, w, h = [float(v) for v in bbox[:4]]
                    # 裁剪到 [0,1]
                    cx = max(0.0, min(1.0, cx))
                    cy = max(0.0, min(1.0, cy))
                    w  = max(0.001, min(1.0, w))
                    h  = max(0.001, min(1.0, h))
                    f.write(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
            self._artifact_transaction().commit([(temp_path, label_path)])
        except Exception as exc:
            logger.error(f"[SyntheticAugmentor] 标注保存失败 {label_path}: {exc}")
            raise
        finally:
            self._cleanup_temporary(temp_path)

    def _save_variant(
        self,
        image_path: Path,
        label_path: Path,
        image: Any,
        bboxes: List,
        labels: List[int],
    ) -> None:
        """Save a generated image/label pair and roll both back on failure."""
        temp_image = image_path.with_name(
            f".{image_path.stem}.{uuid4().hex}.tmp{image_path.suffix}"
        )
        temp_label = label_path.with_name(
            f".{label_path.name}.{uuid4().hex}.stage"
        )
        try:
            if not cv2.imwrite(
                str(temp_image),
                image,
                [cv2.IMWRITE_JPEG_QUALITY, 92],
            ):
                raise OSError(f"failed to encode augmented image: {image_path}")
            self._save_labels(temp_label, bboxes, labels)
            self._artifact_transaction().commit(
                [
                    (temp_image, image_path),
                    (temp_label, label_path),
                ]
            )
        finally:
            self._cleanup_temporary(temp_image)
            self._cleanup_temporary(temp_label)

    def _persistence_retry_settings(self):
        settings = getattr(self, "_filesystem_retry_settings", None)
        if settings is None:
            settings = load_filesystem_retry_settings(getattr(self, "_cfg", None))
            self._filesystem_retry_settings = settings
        return settings

    def _artifact_transaction(self) -> StagedArtifactTransaction:
        return StagedArtifactTransaction(
            self._persistence_retry_settings(),
            logger=logger,
        )

    def _cleanup_temporary(self, path: Path) -> None:
        if not path.exists():
            return
        try:
            retry_filesystem_access_error(
                lambda: path.unlink(missing_ok=True),
                self._persistence_retry_settings(),
            )
        except OSError:
            logger.warning(
                "[SyntheticAugmentor] Failed to remove temporary artifact %s",
                path,
                exc_info=True,
            )


__all__ = ["SyntheticAugmentor", "AugmentResult"]
