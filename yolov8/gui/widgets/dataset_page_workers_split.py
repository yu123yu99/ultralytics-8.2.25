#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Dataset split, merge, and deduplication worker threads."""

from __future__ import annotations

from yolov8.gui.widgets.dataset_page_workers_common import *  # noqa: F403

class _SplitMergeThread(QThread):
    log_msg = Signal(str)
    finished_ok = Signal()
    error_occurred = Signal(str)

    def __init__(
        self,
        mode: str,
        dir_a: str,
        dir_b: str,
        out_dir: str,
        train_r: float,
        val_r: float,
        test_r: float,
        parent=None,
    ):
        super().__init__(parent)
        self._mode = mode
        self._dir_a = Path(dir_a)
        self._dir_b = Path(dir_b) if dir_b else None
        self._out_dir = Path(out_dir) if out_dir else None
        self._train_r = train_r
        self._val_r = val_r
        self._test_r = test_r

    def run(self) -> None:
        try:
            if self._mode == "split":
                self._do_split()
                return
            self._do_merge()
        except Exception as exc:
            logger.exception("SplitMerge worker failed: %s", exc)
            self.error_occurred.emit(str(exc))

    def _do_split(self) -> None:
        import random
        import shutil as sh

        dataset_dir = self._dir_a
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        images: list[Path] = []
        for subdir in ("images", "train/images", "val/images", "test/images"):
            image_dir = dataset_dir / subdir
            if image_dir.exists():
                images.extend(path for path in image_dir.iterdir() if path.suffix.lower() in exts)

        if not images:
            images = [path for path in dataset_dir.iterdir() if path.suffix.lower() in exts]
        if not images:
            self.error_occurred.emit("未找到可切分的图片文件")
            return

        random.shuffle(images)
        total = len(images)
        train_count = int(total * self._train_r)
        val_count = int(total * self._val_r)
        splits = (
            ("train", images[:train_count]),
            ("val", images[train_count : train_count + val_count]),
            ("test", images[train_count + val_count :]),
        )
        out_base = dataset_dir / "_split_output"
        for split_name, split_images in splits:
            if not split_images:
                continue
            (out_base / split_name / "images").mkdir(parents=True, exist_ok=True)
            (out_base / split_name / "labels").mkdir(parents=True, exist_ok=True)
            for image_path in split_images:
                sh.copy2(image_path, out_base / split_name / "images" / image_path.name)
                for label_path in (
                    image_path.parent.parent / "labels" / f"{image_path.stem}.txt",
                    image_path.parent / f"{image_path.stem}.txt",
                    image_path.with_suffix(".txt"),
                ):
                    if label_path.exists():
                        sh.copy2(label_path, out_base / split_name / "labels" / label_path.name)
                        break
            self.log_msg.emit(f"{split_name}: {len(split_images)} -> {out_base / split_name}")

        self.log_msg.emit(f"split output: {out_base}")
        self.finished_ok.emit()

    def _do_merge(self) -> None:
        import shutil as sh

        output_dir = self._out_dir
        if output_dir is None or self._dir_b is None:
            self.error_occurred.emit("merge 模式需要同时提供数据集 B 和输出目录")
            return

        output_dir.mkdir(parents=True, exist_ok=True)
        for split_name in ("train", "val"):
            (output_dir / split_name / "images").mkdir(parents=True, exist_ok=True)
            (output_dir / split_name / "labels").mkdir(parents=True, exist_ok=True)

        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        copied = 0
        for dataset_dir, prefix in ((self._dir_a, "a"), (self._dir_b, "b")):
            for split_name in ("train", "val"):
                image_dir = dataset_dir / split_name / "images"
                label_dir = dataset_dir / split_name / "labels"
                if not image_dir.exists():
                    continue
                for image_path in image_dir.iterdir():
                    if image_path.suffix.lower() not in exts:
                        continue
                    sh.copy2(image_path, output_dir / split_name / "images" / f"{prefix}_{image_path.name}")
                    label_path = label_dir / f"{image_path.stem}.txt"
                    if label_path.exists():
                        sh.copy2(label_path, output_dir / split_name / "labels" / f"{prefix}_{image_path.stem}.txt")
                    copied += 1

        self.log_msg.emit(f"merge finished, copied {copied} images to {output_dir}")
        self.finished_ok.emit()

class _DeduplicationThread(QThread):
    progress = Signal(int)
    finished_ok = Signal(list)
    error_occurred = Signal(str)

    def __init__(self, img_dir: str, threshold: int = 6, parent=None):
        super().__init__(parent)
        self._img_dir = Path(img_dir)
        self._threshold = threshold

    @staticmethod
    def _phash(img_path: Path) -> int | None:
        try:
            import cv2
            import numpy as np

            image = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                return None
            resized = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
            dct = cv2.dct(dct=resized)
            dct_low = dct[:8, :8].flatten()
            median = float(np.median(dct_low))
            bits = (dct_low > median).astype(np.uint8)
            value = 0
            for bit in bits:
                value = (value << 1) | int(bit)
            return value
        except Exception:
            return None

    @staticmethod
    def _hamming(a: int, b: int) -> int:
        return bin(a ^ b).count("1")

    def run(self) -> None:
        try:
            from collections import defaultdict

            exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
            images = [path for path in self._img_dir.rglob("*") if path.suffix.lower() in exts]
            if not images:
                self.error_occurred.emit("目录中未找到图片文件")
                return

            hashes: list[tuple[Path, int]] = []
            for index, image_path in enumerate(images):
                value = self._phash(image_path)
                if value is not None:
                    hashes.append((image_path, value))
                self.progress.emit(int(index / len(images) * 60))

            count = len(hashes)
            parents = list(range(count))

            def find(x: int) -> int:
                while parents[x] != x:
                    parents[x] = parents[parents[x]]
                    x = parents[x]
                return x

            def union(x: int, y: int) -> None:
                parents[find(x)] = find(y)

            total_pairs = count * (count - 1) // 2
            checked = 0
            for left in range(count):
                for right in range(left + 1, count):
                    if self._hamming(hashes[left][1], hashes[right][1]) <= self._threshold:
                        union(left, right)
                    checked += 1
                    if total_pairs and checked % max(1, total_pairs // 40) == 0:
                        self.progress.emit(60 + int(checked / total_pairs * 38))

            groups: dict[int, list[str]] = defaultdict(list)
            for index, (image_path, _) in enumerate(hashes):
                groups[find(index)].append(str(image_path))

            duplicates = [sorted(paths) for paths in groups.values() if len(paths) > 1]
            self.progress.emit(100)
            self.finished_ok.emit(duplicates)
        except Exception as exc:
            logger.exception("Deduplication worker failed: %s", exc)
            self.error_occurred.emit(str(exc))


__all__ = [
    '_SplitMergeThread',
    '_DeduplicationThread',
]
