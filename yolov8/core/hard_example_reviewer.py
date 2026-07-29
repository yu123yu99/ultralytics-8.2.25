#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolov8/core/hard_example_reviewer.py — AI 难样本人工复核数据层

职责：
  - 扫描目录中的图像（.jpg/.jpeg/.png）及同名 YOLO 格式标注文件 (.txt)
  - 维护每张样本的复核状态：pending / approved / rejected
  - 将 approved 样本复制+标注写入目标训练集目录
  - 可选触发增量训练任务
  - 状态持久化到同目录的 _review_state.json

设计约定：
  - 零 GUI 依赖（纯 Python 计算层）
  - 线程安全：所有状态修改通过 threading.Lock 保护
"""
from __future__ import annotations

import json
import logging
import shutil
import threading
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import ClassVar, List, Optional, Dict

logger = logging.getLogger(__name__)

STATE_FILE = "_review_state.json"


class ReviewStatus(str, Enum):
    PENDING  = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


@dataclass
class BoundingBox:
    class_id: int
    cx: float   # 归一化中心 x
    cy: float   # 归一化中心 y
    w:  float   # 归一化宽
    h:  float   # 归一化高
    conf: float = 0.0   # 模型输出置信度（若有）


@dataclass
class HardSample:
    idx:         int
    image_path:  Path
    label_path:  Optional[Path]   # 可能无对应标注文件
    boxes:       List[BoundingBox]
    status:      ReviewStatus = ReviewStatus.PENDING
    conf_score:  float = 0.0      # 该样本的平均置信度（用于排序）

    @property
    def filename(self) -> str:
        return self.image_path.name


class HardExampleReviewer:
    """
    难样本人工复核数据层。

    使用示例::

        reviewer = HardExampleReviewer("/data/hard_examples")
        samples = reviewer.get_samples()
        reviewer.approve(0)
        reviewer.reject(2)
        reviewer.commit_to_dataset("/data/train_extra")
    """

    _IMG_EXTS: ClassVar[set[str]] = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def __init__(self, scan_dir: str) -> None:
        self._dir  = Path(scan_dir)
        self._lock = threading.Lock()
        self._samples: List[HardSample] = []
        self._scan()
        self._load_state()

    # ------------------------------------------------------------------
    # 扫描 & 加载
    # ------------------------------------------------------------------

    def _scan(self) -> None:
        """扫描目录，构建样本列表（按置信度升序，难样本在前）。"""
        if not self._dir.exists():
            logger.warning(f"[Reviewer] 目录不存在: {self._dir}")
            return

        imgs = sorted(
            p for p in self._dir.iterdir()
            if p.is_file() and p.suffix.lower() in self._IMG_EXTS
        )

        samples: List[HardSample] = []
        for i, img_path in enumerate(imgs):
            label_path = img_path.with_suffix(".txt")
            boxes, avg_conf = self._read_label(label_path)
            samples.append(HardSample(
                idx=i,
                image_path=img_path,
                label_path=label_path if label_path.exists() else None,
                boxes=boxes,
                conf_score=avg_conf,
            ))

        # 按平均置信度升序（最难的排前面）
        samples.sort(key=lambda s: s.conf_score)
        with self._lock:
            self._samples = samples
        logger.info(f"[Reviewer] 扫描完成: {len(samples)} 张样本 from {self._dir}")

    @staticmethod
    def _read_label(label_path: Path) -> tuple[List[BoundingBox], float]:
        """
        读取 YOLO 格式标注文件。
        每行格式：class_id cx cy w h [conf]
        返回: (boxes, avg_conf)
        """
        boxes: List[BoundingBox] = []
        if not label_path.exists():
            return boxes, 0.0

        try:
            with open(label_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cls_id = int(parts[0])
                    cx, cy, w, h = map(float, parts[1:5])
                    conf = float(parts[5]) if len(parts) >= 6 else 0.5
                    boxes.append(BoundingBox(cls_id, cx, cy, w, h, conf))
        except Exception as exc:
            logger.debug(f"[Reviewer] 读取标注失败: {label_path} — {exc}")

        avg_conf = (sum(b.conf for b in boxes) / len(boxes)) if boxes else 0.0
        return boxes, avg_conf

    def _state_file(self) -> Path:
        return self._dir / STATE_FILE

    def _load_state(self) -> None:
        """恢复持久化复核状态。"""
        sf = self._state_file()
        if not sf.exists():
            return
        try:
            with open(sf, "r", encoding="utf-8") as f:
                state: Dict[str, str] = json.load(f)
            with self._lock:
                for s in self._samples:
                    key = s.filename
                    if key in state:
                        s.status = ReviewStatus(state[key])
        except Exception as exc:
            logger.debug(f"[Reviewer] 加载复核状态失败: {exc}")

    def _save_state(self) -> None:
        """持久化当前复核状态到 JSON。"""
        with self._lock:
            state = {s.filename: s.status.value for s in self._samples}
        try:
            with open(self._state_file(), "w", encoding="utf-8") as f:
                json.dump(state, f, ensure_ascii=False, indent=2)
        except Exception as exc:
            logger.debug(f"[Reviewer] 保存复核状态失败: {exc}")

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------

    def get_samples(self) -> List[HardSample]:
        """返回样本列表（浅拷贝）。"""
        with self._lock:
            return list(self._samples)

    def approve(self, idx: int) -> None:
        """批准指定索引样本。"""
        with self._lock:
            if 0 <= idx < len(self._samples):
                self._samples[idx].status = ReviewStatus.APPROVED
        self._save_state()

    def reject(self, idx: int) -> None:
        """拒绝指定索引样本。"""
        with self._lock:
            if 0 <= idx < len(self._samples):
                self._samples[idx].status = ReviewStatus.REJECTED
        self._save_state()

    def set_status(self, idx: int, status: ReviewStatus) -> None:
        """通用状态设置。"""
        with self._lock:
            if 0 <= idx < len(self._samples):
                self._samples[idx].status = status
        self._save_state()

    def modify_boxes(self, idx: int, new_boxes: List[BoundingBox]) -> None:
        """修正指定样本的标注框并保存到 txt 文件。"""
        with self._lock:
            if not (0 <= idx < len(self._samples)):
                return
            sample = self._samples[idx]
            sample.boxes = new_boxes

        lp = sample.label_path or sample.image_path.with_suffix(".txt")
        try:
            lines = [
                f"{b.class_id} {b.cx:.6f} {b.cy:.6f} {b.w:.6f} {b.h:.6f}"
                for b in new_boxes
            ]
            with open(lp, "w", encoding="utf-8") as f:
                f.write("\n".join(lines))
            with self._lock:
                sample.label_path = lp
        except Exception as exc:
            logger.error(f"[Reviewer] 写标注失败: {exc}")

    def commit_to_dataset(self, target_dir: str, allowed_filenames: set[str] | None = None) -> int:
        """
        将 approved 样本（图像 + 标注）复制到目标训练集目录。
        返回实际复制的样本数。
        """
        target = Path(target_dir)
        img_dir   = target / "images" / "train"
        label_dir = target / "labels" / "train"
        img_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

        count = 0
        with self._lock:
            approved = [s for s in self._samples if s.status == ReviewStatus.APPROVED]
            if allowed_filenames is not None:
                approved = [s for s in approved if s.filename in allowed_filenames]

        for s in approved:
            try:
                shutil.copy2(s.image_path, img_dir / s.filename)
                if s.label_path and s.label_path.exists():
                    shutil.copy2(s.label_path, label_dir / s.label_path.name)
                else:
                    # 写空标注（若无框则为负样本）
                    (label_dir / s.image_path.with_suffix(".txt").name).write_text("")
                count += 1
            except Exception as exc:
                logger.error(f"[Reviewer] 复制失败: {s.filename} — {exc}")

        logger.info(f"[Reviewer] 已提交 {count} 张样本到 {target}")
        return count

    def trigger_incremental(self, dataset_dir: str) -> bool:
        """
        触发增量训练（调用 IncrementalTrainer）。
        返回是否成功提交。
        """
        try:
            from yolov8.core.incremental_train import IncrementalTrainer
            trainer = IncrementalTrainer(cfg=None)
            trainer.add_dataset(dataset_dir)
            trainer.schedule()
            logger.info("[Reviewer] 增量训练任务已提交")
            return True
        except Exception as exc:
            logger.error(f"[Reviewer] 提交增量训练失败: {exc}")
            return False

    @property
    def stats(self) -> dict:
        """返回统计摘要。"""
        with self._lock:
            total    = len(self._samples)
            approved = sum(1 for s in self._samples if s.status == ReviewStatus.APPROVED)
            rejected = sum(1 for s in self._samples if s.status == ReviewStatus.REJECTED)
        return {
            "total":    total,
            "approved": approved,
            "rejected": rejected,
            "pending":  total - approved - rejected,
        }


__all__ = ["HardExampleReviewer", "HardSample", "BoundingBox", "ReviewStatus"]
