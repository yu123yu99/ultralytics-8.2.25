#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Dataset augmentation worker and image/label transform helpers."""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import QThread, Signal


logger = logging.getLogger(__name__)


class _AugmentThread(QThread):
    """Background worker for advanced dataset augmentation."""

    log_msg = Signal(str)
    progress = Signal(int)
    result_ready = Signal(dict)
    error_occurred = Signal(str)

    def __init__(
        self,
        img_dir: str,
        lbl_dir: str,
        out_dir: str,
        n_per_img: int,
        copy_orig: bool,
        ops: dict,
        parent=None,
    ):
        super().__init__(parent)
        self._img_dir = Path(img_dir)
        self._lbl_dir = Path(lbl_dir)
        self._out_dir = Path(out_dir) if out_dir else None
        self._n_per_img = n_per_img
        self._copy_orig = copy_orig
        self._ops = ops

    def run(self) -> None:
        try:
            import cv2
            import numpy as np
            import random
            import shutil as _sh
        except ImportError:
            self.error_occurred.emit("请安装 opencv-python 和 numpy")
            return

        try:
            exts = {".jpg", ".jpeg", ".png", ".bmp"}
            imgs = [p for p in self._img_dir.iterdir() if p.suffix.lower() in exts]
            if not imgs:
                self.error_occurred.emit("图像目录中未找到图片")
                return

            out_base = self._out_dir if self._out_dir else self._img_dir.parent / "augmented"
            out_imgs = out_base / "images"
            out_lbls = out_base / "labels"
            out_imgs.mkdir(parents=True, exist_ok=True)
            out_lbls.mkdir(parents=True, exist_ok=True)

            self.log_msg.emit(f"共 {len(imgs)} 张图 | 每图 {self._n_per_img} 次 | 输出: {out_base}")

            aug_count = 0
            total = len(imgs) * self._n_per_img

            if self._copy_orig:
                for path in imgs:
                    _sh.copy2(path, out_imgs / path.name)
                    label_path = self._lbl_dir / (path.stem + ".txt")
                    if label_path.exists():
                        _sh.copy2(label_path, out_lbls / label_path.name)

            for img_idx, img_path in enumerate(imgs):
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                height, width = img.shape[:2]
                label_path = self._lbl_dir / (img_path.stem + ".txt")
                labels_raw = label_path.read_text(encoding="utf-8").strip() if label_path.exists() else ""

                for aug_i in range(self._n_per_img):
                    out_img = img.copy()
                    out_lbls_txt = labels_raw

                    if self._ops.get("flip_h") and np.random.rand() > 0.5:
                        out_img = cv2.flip(out_img, 1)
                        out_lbls_txt = _flip_labels(out_lbls_txt, "h")

                    if self._ops.get("flip_v") and np.random.rand() > 0.5:
                        out_img = cv2.flip(out_img, 0)
                        out_lbls_txt = _flip_labels(out_lbls_txt, "v")

                    if self._ops.get("rotate"):
                        angle = np.random.uniform(-15, 15)
                        out_img, out_lbls_txt = _rotate_img_labels(out_img, out_lbls_txt, angle)

                    if self._ops.get("bright"):
                        beta = np.random.randint(-40, 40)
                        alpha = np.random.uniform(0.7, 1.3)
                        out_img = cv2.convertScaleAbs(out_img, alpha=alpha, beta=beta)

                    if self._ops.get("hsv"):
                        hsv = cv2.cvtColor(out_img, cv2.COLOR_BGR2HSV).astype(np.float32)
                        hsv[:, :, 0] = (hsv[:, :, 0] + np.random.uniform(-18, 18)) % 180
                        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * np.random.uniform(0.7, 1.3), 0, 255)
                        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * np.random.uniform(0.7, 1.3), 0, 255)
                        out_img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

                    if self._ops.get("noise"):
                        noise = np.random.normal(0, 12, out_img.shape).astype(np.int16)
                        out_img = np.clip(out_img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

                    if self._ops.get("blur") and np.random.rand() > 0.4:
                        choice = np.random.randint(0, 3)
                        ks = np.random.choice([3, 5])
                        if choice == 0:
                            out_img = cv2.GaussianBlur(out_img, (ks, ks), 0)
                        elif choice == 1:
                            kk = max(3, ks | 1)
                            out_img = cv2.medianBlur(out_img, kk)
                        else:
                            deg = np.random.randint(5, 12)
                            angle = np.random.uniform(0, 360)
                            matrix = cv2.getRotationMatrix2D((deg / 2, deg / 2), angle, 1)
                            kernel = np.diag(np.ones(deg))
                            kernel = cv2.warpAffine(kernel, matrix, (deg, deg)) / deg
                            out_img = cv2.filter2D(out_img, -1, kernel)

                    if self._ops.get("scale"):
                        scale = np.random.uniform(0.85, 1.15)
                        nh, nw = int(height * scale), int(width * scale)
                        resized = cv2.resize(out_img, (nw, nh))
                        out_img = np.zeros_like(img)
                        py = max(0, (height - nh) // 2)
                        px = max(0, (width - nw) // 2)
                        ey = min(height, py + nh)
                        ex = min(width, px + nw)
                        out_img[py:ey, px:ex] = resized[: ey - py, : ex - px]
                        new_lines = []
                        for line in out_lbls_txt.splitlines():
                            parts = line.strip().split()
                            if len(parts) < 5:
                                continue
                            cid = parts[0]
                            cx_n, cy_n, bw_n, bh_n = map(float, parts[1:5])
                            cx_n = (cx_n * nw + px) / width
                            cy_n = (cy_n * nh + py) / height
                            bw_n = bw_n * nw / width
                            bh_n = bh_n * nh / height
                            cx_n = max(0.0, min(1.0, cx_n))
                            cy_n = max(0.0, min(1.0, cy_n))
                            bw_n = max(0.01, min(1.0, bw_n))
                            bh_n = max(0.01, min(1.0, bh_n))
                            new_lines.append(f"{cid} {cx_n:.6f} {cy_n:.6f} {bw_n:.6f} {bh_n:.6f}")
                        out_lbls_txt = "\n".join(new_lines)

                    if self._ops.get("cutout"):
                        for _ in range(np.random.randint(1, 4)):
                            cw = np.random.randint(width // 10, width // 5)
                            ch = np.random.randint(height // 10, height // 5)
                            cx_c = np.random.randint(0, width - cw)
                            cy_c = np.random.randint(0, height - ch)
                            out_img[cy_c : cy_c + ch, cx_c : cx_c + cw] = 0

                    if self._ops.get("mosaic") and len(imgs) >= 4:
                        picks = [img_path] + [random.choice(imgs) for _ in range(3)]
                        mosaic_img, mosaic_lbl = _make_mosaic(picks, self._lbl_dir, width, height)
                        if mosaic_img is not None:
                            out_img = mosaic_img
                            out_lbls_txt = mosaic_lbl

                    stem = f"{img_path.stem}_aug{aug_i:03d}"
                    cv2.imwrite(str(out_imgs / (stem + img_path.suffix)), out_img)
                    (out_lbls / (stem + ".txt")).write_text(out_lbls_txt, encoding="utf-8")
                    aug_count += 1
                    pct = int(aug_count / total * 100)
                    if aug_count % 10 == 0:
                        self.progress.emit(pct)

                if (img_idx + 1) % 20 == 0:
                    self.log_msg.emit(f"进度: {img_idx + 1}/{len(imgs)} 张原图处理完毕")

            self.progress.emit(100)
            self.log_msg.emit(f"完成！共生成 {aug_count} 张增强图 -> {out_base}")
            self.result_ready.emit({"augmented_images": aug_count, "output_dir": str(out_base)})
        except Exception as exc:
            logger.exception("数据增强线程异常")
            self.error_occurred.emit(str(exc))


def _flip_labels(labels_raw: str, axis: str) -> str:
    lines = []
    for line in labels_raw.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cid, cx, cy, bw, bh = parts[0], *map(float, parts[1:5])
        if axis == "h":
            cx = 1.0 - cx
        else:
            cy = 1.0 - cy
        lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return "\n".join(lines)


def _rotate_img_labels(img, labels_raw: str, angle: float):
    import cv2
    import numpy as np

    height, width = img.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1)
    rotated_img = cv2.warpAffine(img, matrix, (width, height), borderMode=cv2.BORDER_REFLECT_101)
    lines = []
    for line in labels_raw.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cid = parts[0]
        cx_n, cy_n, bw_n, bh_n = map(float, parts[1:5])
        cx_p, cy_p = cx_n * width, cy_n * height
        half_bw, half_bh = bw_n * width / 2, bh_n * height / 2
        corners = np.array(
            [
                [cx_p - half_bw, cy_p - half_bh, 1],
                [cx_p + half_bw, cy_p - half_bh, 1],
                [cx_p + half_bw, cy_p + half_bh, 1],
                [cx_p - half_bw, cy_p + half_bh, 1],
            ]
        )
        rotated = (matrix @ corners.T).T
        x_min = max(0, rotated[:, 0].min())
        y_min = max(0, rotated[:, 1].min())
        x_max = min(width, rotated[:, 0].max())
        y_max = min(height, rotated[:, 1].max())
        new_cx = ((x_min + x_max) / 2) / width
        new_cy = ((y_min + y_max) / 2) / height
        new_bw = (x_max - x_min) / width
        new_bh = (y_max - y_min) / height
        if new_bw > 0.01 and new_bh > 0.01:
            lines.append(f"{cid} {new_cx:.6f} {new_cy:.6f} {new_bw:.6f} {new_bh:.6f}")
    return rotated_img, "\n".join(lines)


def _make_mosaic(picks: list, lbl_dir: Path, width: int, height: int):
    import cv2
    import numpy as np

    mosaic = np.zeros((height * 2, width * 2, 3), dtype=np.uint8)
    labels_all = []
    positions = [(0, 0), (width, 0), (0, height), (width, height)]
    for pick, (xo, yo) in zip(picks, positions):
        img = cv2.imread(str(pick))
        if img is None:
            return None, ""
        img = cv2.resize(img, (width, height))
        mosaic[yo : yo + height, xo : xo + width] = img
        label_path = lbl_dir / (pick.stem + ".txt")
        if label_path.exists():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cid = parts[0]
                cx_n, cy_n, bw_n, bh_n = map(float, parts[1:5])
                new_cx = (cx_n * width + xo) / (width * 2)
                new_cy = (cy_n * height + yo) / (height * 2)
                new_bw = bw_n / 2
                new_bh = bh_n / 2
                labels_all.append(f"{cid} {new_cx:.6f} {new_cy:.6f} {new_bw:.6f} {new_bh:.6f}")

    mosaic = mosaic[height // 2 : height // 2 + height, width // 2 : width // 2 + width]
    final_lines = []
    x_start = 0.25
    y_start = 0.25
    for line in labels_all:
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cid = parts[0]
        cx_n, cy_n, bw_n, bh_n = map(float, parts[1:5])
        new_cx = (cx_n - x_start) / 0.5
        new_cy = (cy_n - y_start) / 0.5
        new_bw = bw_n / 0.5
        new_bh = bh_n / 0.5
        if 0 < new_cx < 1 and 0 < new_cy < 1 and new_bw > 0.01 and new_bh > 0.01:
            new_cx = max(0, min(1, new_cx))
            new_cy = max(0, min(1, new_cy))
            new_bw = max(0.01, min(1, new_bw))
            new_bh = max(0.01, min(1, new_bh))
            final_lines.append(f"{cid} {new_cx:.6f} {new_cy:.6f} {new_bw:.6f} {new_bh:.6f}")
    return mosaic, "\n".join(final_lines)
