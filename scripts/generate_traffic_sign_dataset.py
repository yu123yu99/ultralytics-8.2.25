#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
交通标志数据集生成器 v1.0
生成 9 类交通标志 YOLO 格式数据集（纯 OpenCV 合成图像）。

DATASET_META 协议：供 GUI DatasetFactoryDialog 自动扫描注册。
"""

from __future__ import annotations

import argparse
import sys

# Windows GBK 终端兼容
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import os
import math
import random
from pathlib import Path

# ── 数据集工厂元数据协议 ──────────────────────────────────────
DATASET_META = {
    "display_name": "交通标志 v1.0",
    "description": (
        "生成 9 类合成交通标志（限速30/60/80、禁止通行、停车让行、警告、"
        "人行横道、禁止停车、右转弯），OpenCV 绘制，含旋转/模糊/亮度扰动。"
    ),
    "classes": [
        "speed_30",
        "speed_60",
        "speed_80",
        "no_entry",
        "stop",
        "warning",
        "crosswalk",
        "no_parking",
        "turn_right",
    ],
    "params": {},
}

try:
    import cv2
    import numpy as np
except ImportError:
    print("❌ 错误：缺少依赖库。请执行：pip install opencv-python numpy")
    sys.exit(1)


def _load_bg_images(bg_dir: str) -> list[str]:
    if not bg_dir:
        return []
    root = Path(bg_dir)
    if not root.is_dir():
        return []
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return [str(path) for path in sorted(root.iterdir()) if path.suffix.lower() in exts]


def _normalize_class_filter(selected_classes):
    if selected_classes in (None, ""):
        return []
    if isinstance(selected_classes, str):
        raw_items = selected_classes.replace(";", ",").split(",")
    else:
        raw_items = []
        for item in selected_classes:
            raw_items.extend(str(item).replace(";", ",").split(","))
    return [item.strip() for item in raw_items if item.strip()]


# ── 常量定义 ──────────────────────────────────────────────────
CLASS_NAMES = [
    "speed_30",  # 0  限速30
    "speed_60",  # 1  限速60
    "speed_80",  # 2  限速80
    "no_entry",  # 3  禁止通行
    "stop",  # 4  停车让行
    "warning",  # 5  警告
    "crosswalk",  # 6  人行横道
    "no_parking",  # 7  禁止停车
    "turn_right",  # 8  右转弯
]

# 所有已知类别（用于筛选时的索引边界）
_ALL_CLASS_NAMES = CLASS_NAMES[:]

# ── 绘制函数 ──────────────────────────────────────────────────


def _rotate_image(img: np.ndarray, angle: float) -> np.ndarray:
    """以图像中心旋转，黑色填充边缘。"""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderValue=(0, 0, 0))


def _apply_blur(img: np.ndarray) -> np.ndarray:
    """随机高斯或运动模糊。"""
    if random.random() < 0.3:
        k = random.choice([3, 5])
        return cv2.GaussianBlur(img, (k, k), 0)
    return img


def _adjust_brightness(img: np.ndarray) -> np.ndarray:
    """随机亮度偏移 ±40。"""
    delta = random.randint(-40, 40)
    arr = img.astype(np.int16) + delta
    return np.clip(arr, 0, 255).astype(np.uint8)


def _draw_circular_sign(
    canvas: np.ndarray,
    cx: int,
    cy: int,
    radius: int,
    border_color: tuple,
    fill_color: tuple,
    label: str,
    text_color: tuple = (255, 255, 255),
) -> np.ndarray:
    """绘制圆形标志（禁止类 / 限速类）。"""
    cv2.circle(canvas, (cx, cy), radius, border_color, -1)
    cv2.circle(canvas, (cx, cy), int(radius * 0.85), fill_color, -1)
    font_scale = radius / 45.0
    thickness = max(1, int(radius / 25))
    size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    tx = cx - size[0] // 2
    ty = cy + size[1] // 2
    cv2.putText(
        canvas,
        label,
        (tx, ty),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )
    return canvas


def _draw_octagon(canvas: np.ndarray, cx: int, cy: int, radius: int) -> np.ndarray:
    """绘制红色八边形 STOP 标志。"""
    pts = []
    for i in range(8):
        angle = math.pi / 8 + i * math.pi / 4
        px = int(cx + radius * math.cos(angle))
        py = int(cy + radius * math.sin(angle))
        pts.append([px, py])
    pts_np = np.array(pts, np.int32)
    cv2.fillPoly(canvas, [pts_np], (0, 0, 200))
    cv2.polylines(canvas, [pts_np], True, (255, 255, 255), max(2, radius // 20))
    fs = radius / 45.0
    th = max(1, int(radius / 25))
    size, _ = cv2.getTextSize("STOP", cv2.FONT_HERSHEY_SIMPLEX, fs, th)
    cv2.putText(
        canvas,
        "STOP",
        (cx - size[0] // 2, cy + size[1] // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        fs,
        (255, 255, 255),
        th,
        cv2.LINE_AA,
    )
    return canvas


def _draw_triangle_sign(
    canvas: np.ndarray, cx: int, cy: int, radius: int, sign_type: str
) -> np.ndarray:
    """绘制三角形警告 / 人行横道标志。"""
    h = int(radius * math.sqrt(3))
    pts = np.array(
        [
            [cx, cy - int(h * 0.67)],
            [cx - radius, cy + int(h * 0.33)],
            [cx + radius, cy + int(h * 0.33)],
        ],
        np.int32,
    )
    cv2.fillPoly(canvas, [pts], (0, 0, 220))  # 红色边框
    inner = (pts * 0.85 + np.array([cx, cy]) * 0.15).astype(np.int32)
    cv2.fillPoly(canvas, [inner], (0, 200, 220))  # 黄色内部
    fs = radius / 55.0
    th = max(1, int(radius / 30))
    label = "!" if sign_type == "warning" else "P"
    size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
    cv2.putText(
        canvas,
        label,
        (cx - size[0] // 2, cy + size[1] // 2 + 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        fs,
        (0, 0, 0),
        th,
        cv2.LINE_AA,
    )
    return canvas


def _draw_arrow_sign(canvas: np.ndarray, cx: int, cy: int, radius: int) -> np.ndarray:
    """绘制蓝色圆形右转弯箭头标志。"""
    cv2.circle(canvas, (cx, cy), radius, (200, 100, 0), -1)  # 蓝色
    cv2.circle(canvas, (cx, cy), int(radius * 0.85), (220, 140, 20), -1)
    # 画一个简单右箭头
    pts_body = np.array(
        [
            [cx - radius // 3, cy - radius // 6],
            [cx + radius // 8, cy - radius // 6],
            [cx + radius // 8, cy - radius // 3],
            [cx + radius // 2, cy],
            [cx + radius // 8, cy + radius // 3],
            [cx + radius // 8, cy + radius // 6],
            [cx - radius // 3, cy + radius // 6],
        ],
        np.int32,
    )
    cv2.fillPoly(canvas, [pts_body], (255, 255, 255))
    return canvas


def _draw_no_parking(canvas: np.ndarray, cx: int, cy: int, radius: int) -> np.ndarray:
    """绘制禁止停车（圆形红色斜线P）。"""
    cv2.circle(canvas, (cx, cy), radius, (0, 0, 200), -1)
    cv2.circle(canvas, (cx, cy), int(radius * 0.82), (255, 255, 255), -1)
    fs = radius / 38.0
    th = max(1, int(radius / 20))
    size, _ = cv2.getTextSize("P", cv2.FONT_HERSHEY_SIMPLEX, fs, th)
    cv2.putText(
        canvas,
        "P",
        (cx - size[0] // 2, cy + size[1] // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        fs,
        (0, 0, 180),
        th,
        cv2.LINE_AA,
    )
    # 斜线
    diag = int(radius * 0.75)
    cv2.line(
        canvas,
        (cx - diag, cy - diag),
        (cx + diag, cy + diag),
        (0, 0, 200),
        max(3, radius // 12),
    )
    return canvas


# ── 各类绘制分派 ──────────────────────────────────────────────


def _draw_sign(
    canvas: np.ndarray, class_id: int, cx: int, cy: int, radius: int
) -> np.ndarray:
    if class_id == 0:  # speed_30
        _draw_circular_sign(
            canvas, cx, cy, radius, (0, 0, 200), (255, 255, 255), "30", (200, 0, 0)
        )
    elif class_id == 1:  # speed_60
        _draw_circular_sign(
            canvas, cx, cy, radius, (0, 0, 200), (255, 255, 255), "60", (200, 0, 0)
        )
    elif class_id == 2:  # speed_80
        _draw_circular_sign(
            canvas, cx, cy, radius, (0, 0, 200), (255, 255, 255), "80", (200, 0, 0)
        )
    elif class_id == 3:  # no_entry（红色实心圆 + 白横条）
        cv2.circle(canvas, (cx, cy), radius, (0, 0, 200), -1)
        bw = int(radius * 0.6)
        bh = int(radius * 0.25)
        cv2.rectangle(
            canvas, (cx - bw, cy - bh), (cx + bw, cy + bh), (255, 255, 255), -1
        )
    elif class_id == 4:  # stop
        _draw_octagon(canvas, cx, cy, radius)
    elif class_id == 5:  # warning
        _draw_triangle_sign(canvas, cx, cy, radius, "warning")
    elif class_id == 6:  # crosswalk
        _draw_triangle_sign(canvas, cx, cy, radius, "crosswalk")
    elif class_id == 7:  # no_parking
        _draw_no_parking(canvas, cx, cy, radius)
    elif class_id == 8:  # turn_right
        _draw_arrow_sign(canvas, cx, cy, radius)
    return canvas


# ── 主生成函数 ────────────────────────────────────────────────


def generate_traffic_sign_dataset(
    output_dir: str | None = None,
    num_images: int | None = None,
    img_size: int = 640,
    val_ratio: float | None = None,
    bg_dir: str | None = None,
    selected_classes=None,
) -> None:
    """
    【交通标志 v1.0】数据集生成引擎
    支持从 FACTORY_* 环境变量接收 GUI 传递参数。
    """
    output_dir = output_dir or os.environ.get(
        "FACTORY_OUTPUT_DIR", "datasets/traffic_signs"
    )
    num_images = int(os.environ.get("FACTORY_NUM_IMAGES", num_images or 500))
    val_ratio = float(
        os.environ.get("FACTORY_VAL_RATIO", val_ratio if val_ratio is not None else 0.2)
    )
    min_radius = max(8, int(img_size * 0.06))
    max_radius = min(max(8, img_size // 3), max(min_radius, int(img_size * 0.18)))
    bg_images = _load_bg_images(os.environ.get("FACTORY_BG_DIR", bg_dir or "").strip())

    for sub in [
        "train/images",
        "train/labels",
        "val/images",
        "val/labels",
        "visualized_samples",
    ]:
        os.makedirs(f"{output_dir}/{sub}", exist_ok=True)

    # 类别筛选：支持 GUI 传入的 FACTORY_SELECTED_CLASSES
    selected_tokens = _normalize_class_filter(
        selected_classes
    ) or _normalize_class_filter(os.environ.get("FACTORY_SELECTED_CLASSES", ""))
    if selected_tokens:
        selected = set(selected_tokens)
        active_classes = [n for n in _ALL_CLASS_NAMES if n in selected]
    else:
        active_classes = _ALL_CLASS_NAMES[:]

    if not active_classes:
        print("⚠️ 没有可生成的类别，请检查选中项。")
        return

    # 重建 class_id 映射（局部从 0 开始）
    class_id_map = {name: i for i, name in enumerate(active_classes)}
    print(
        f"🚦 正在启动【交通标志 v1.0】生成引擎… 共 {num_images} 张，将生成 {len(active_classes)} 类"
    )

    for i in range(num_images):
        split = "train" if i < num_images * (1 - val_ratio) else "val"
        # 1. 背景生成：优先使用真实背景
        if bg_images:
            bg_path = random.choice(bg_images)
            bg = cv2.imread(bg_path)
            if bg is not None:
                img = cv2.resize(bg, (img_size, img_size))
                img = cv2.GaussianBlur(img, (3, 3), 0)
            else:
                bg_val = random.randint(80, 150)
                img = np.full((img_size, img_size, 3), bg_val, dtype=np.uint8)
        else:
            bg_val = random.randint(80, 150)
            img = np.full((img_size, img_size, 3), bg_val, dtype=np.uint8)
            noise = np.random.randint(-20, 20, img.shape, dtype=np.int16)
            img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # 2. 绘制 1-4 个随机标志
        num_objects = random.randint(1, 4)
        labels: list[str] = []

        for _ in range(num_objects):
            name = random.choice(active_classes)
            class_id = class_id_map[name]
            orig_id = _ALL_CLASS_NAMES.index(name)
            radius = random.randint(min_radius, max_radius)
            cx = random.randint(radius, img_size - radius)
            cy = random.randint(radius, img_size - radius)

            # 在独立图层上绘制后叠加，避免颜色污染
            layer = np.zeros_like(img)
            layer = _draw_sign(
                layer, orig_id, cx, cy, radius
            )  # Use orig_id for drawing logic

            # 单体旋转
            angle = random.uniform(-15, 15)
            layer = _rotate_image(layer, angle)

            mask = cv2.cvtColor(layer, cv2.COLOR_BGR2GRAY) > 0
            img[mask] = layer[mask]

            # 计算 bbox（裁剪至画面内）
            x1 = max(0, cx - radius)
            y1 = max(0, cy - radius)
            x2 = min(img_size, cx + radius)
            y2 = min(img_size, cy + radius)
            w, h = x2 - x1, y2 - y1
            if w > 10 and h > 10:
                labels.append(
                    f"{class_id} "
                    f"{(x1 + w / 2) / img_size:.6f} "
                    f"{(y1 + h / 2) / img_size:.6f} "
                    f"{w / img_size:.6f} "
                    f"{h / img_size:.6f}"
                )

        # 3. 后处理
        img = _apply_blur(img)
        img = _adjust_brightness(img)

        # 4. 保存前5张带框预览
        if i < 5:
            vis = img.copy()
            for lb in labels:
                cid, cx_n, cy_n, lw_n, lh_n = map(float, lb.split())
                ix = int(cx_n * img_size)
                iy = int(cy_n * img_size)
                iw = int(lw_n * img_size)
                ih = int(lh_n * img_size)
                cv2.rectangle(
                    vis,
                    (ix - iw // 2, iy - ih // 2),
                    (ix + iw // 2, iy + ih // 2),
                    (0, 255, 0),
                    2,
                )
                cv2.putText(
                    vis,
                    active_classes[int(cid)],
                    (ix - iw // 2, iy - ih // 2 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (0, 255, 0),
                    1,
                    cv2.LINE_AA,
                )
            cv2.imwrite(f"{output_dir}/visualized_samples/check_{i}.jpg", vis)

        # 5. 保存
        cv2.imwrite(f"{output_dir}/{split}/images/img_{i:05d}.jpg", img)
        with open(
            f"{output_dir}/{split}/labels/img_{i:05d}.txt", "w", encoding="utf-8"
        ) as f:
            f.write("\n".join(labels))

        if (i + 1) % 100 == 0:
            print(f"已生成: {i + 1}/{num_images}")

    # 6. data.yaml
    with open(f"{output_dir}/data.yaml", "w", encoding="utf-8") as f:
        f.write(f"path: {os.path.abspath(output_dir)}\n")
        f.write("train: train/images\nval: val/images\n")
        f.write("names:\n")
        for k, v in enumerate(active_classes):
            f.write(f"  {k}: {v}\n")

    preview_path = os.path.abspath(f"{output_dir}/visualized_samples")
    print(f"✅ 生成完成！预览图路径: {preview_path}")


def _build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Generate a synthetic YOLO traffic-sign dataset."
    )
    parser.add_argument("--output-dir", default=None, help="Output dataset directory.")
    parser.add_argument(
        "--num-images", type=int, default=None, help="Number of images to generate."
    )
    parser.add_argument(
        "--img-size", type=int, default=640, help="Square image size in pixels."
    )
    parser.add_argument(
        "--val-ratio", type=float, default=None, help="Validation split ratio."
    )
    parser.add_argument(
        "--bg-dir", default=None, help="Optional background image directory."
    )
    parser.add_argument(
        "--classes",
        nargs="*",
        default=None,
        help="Optional traffic-sign class filters, for example speed_30 stop.",
    )
    return parser


def main(argv=None):
    args = _build_arg_parser().parse_args(argv)
    generate_traffic_sign_dataset(
        output_dir=args.output_dir,
        num_images=args.num_images,
        img_size=args.img_size,
        val_ratio=args.val_ratio,
        bg_dir=args.bg_dir,
        selected_classes=args.classes,
    )


if __name__ == "__main__":
    main()
