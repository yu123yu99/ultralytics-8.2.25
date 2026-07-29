#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数字牌数据集生成器 v1.0
生成 10 类（0-9）合成数字卡片 YOLO 格式数据集。

DATASET_META 协议：供 GUI DatasetFactoryDialog 自动扫描注册。
"""

from __future__ import annotations

import sys

# Windows GBK 终端兼容
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import os
import random

# ── 数据集工厂元数据协议 ──────────────────────────────────────
DATASET_META = {
    "display_name": "数字牌 0-9 v1.0",
    "description": (
        "生成 10 类数字卡（0-9），白底/彩底黑字，含随机倒斜、"
        "背景纹理、高斯噪声，适合数字/点数读取任务。"
    ),
    "classes": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
    "params": {},
}

try:
    import cv2
    import numpy as np
except ImportError:
    print("❌ 错误：缺少依赖库。请执行：pip install opencv-python numpy")
    sys.exit(1)


# ── 常量定义 ──────────────────────────────────────────────────
CLASS_NAMES = [str(d) for d in range(10)]  # ["0", "1", ..., "9"]

# 数字牌背景颜色方案 (BGR)
_BG_PALETTES = [
    (255, 255, 255),  # 白色
    (240, 240, 220),  # 象牙
    (200, 230, 200),  # 浅绿
    (200, 210, 240),  # 浅蓝
    (230, 200, 230),  # 浅紫
    (30, 30, 30),  # 深黑（浅色字）
]

_FONTS = [
    cv2.FONT_HERSHEY_SIMPLEX,
    cv2.FONT_HERSHEY_DUPLEX,
    cv2.FONT_HERSHEY_TRIPLEX,
    cv2.FONT_HERSHEY_COMPLEX,
]


# ── 工具函数 ──────────────────────────────────────────────────


def _add_noise(img: np.ndarray, sigma: float = 10.0) -> np.ndarray:
    """添加高斯噪声。"""
    noise = np.random.normal(0, sigma, img.shape).astype(np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _add_stripe_bg(img: np.ndarray) -> np.ndarray:
    """随机添加条纹背景干扰。"""
    h, w = img.shape[:2]
    num_lines = random.randint(3, 10)
    for _ in range(num_lines):
        y = random.randint(0, h)
        color = tuple(random.randint(150, 220) for _ in range(3))
        cv2.line(img, (0, y), (w, y), color, random.randint(1, 3))
    return img


def _rotate_card(img: np.ndarray, angle: float) -> tuple[np.ndarray, np.ndarray]:
    """旋转图像，返回旋转后的图像及用于定位的旋转矩阵。"""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    rotated = cv2.warpAffine(img, M, (w, h), borderValue=(128, 128, 128))
    return rotated, M


def _draw_card(digit: int, card_w: int, card_h: int) -> np.ndarray:
    """绘制一张数字卡片（含边框）。"""
    bg_color = random.choice(_BG_PALETTES)
    card = np.full((card_h, card_w, 3), bg_color, dtype=np.uint8)

    # 随机背景纹理
    if random.random() < 0.4:
        card = _add_stripe_bg(card)

    # 圆角矩形边框（用矩形模拟）
    border_color = tuple(max(0, c - 80) for c in bg_color)
    cv2.rectangle(
        card, (4, 4), (card_w - 5, card_h - 5), border_color, max(2, card_w // 30)
    )

    # 绘制数字
    font = random.choice(_FONTS)
    text = str(digit)
    # 深色背景用白字，浅色背景用黑字
    is_dark = sum(bg_color) < 300
    text_color = (220, 220, 220) if is_dark else (20, 20, 20)

    font_scale = card_w / 70.0 * random.uniform(0.85, 1.15)
    thickness = max(2, int(card_w / 25))

    size, baseline = cv2.getTextSize(text, font, font_scale, thickness)
    tx = (card_w - size[0]) // 2
    ty = (card_h + size[1]) // 2

    # 微小偏移扰动
    tx += random.randint(-5, 5)
    ty += random.randint(-5, 5)

    cv2.putText(
        card, text, (tx, ty), font, font_scale, text_color, thickness, cv2.LINE_AA
    )
    return card


# ── 主生成函数 ────────────────────────────────────────────────


def generate_digit_card_dataset(
    output_dir: str | None = None, num_images: int | None = None, img_size: int = 640
) -> None:
    """
    【数字牌 0-9 v1.0】数据集生成引擎
    支持从 FACTORY_* 环境变量接收 GUI 传递参数。
    """
    output_dir = output_dir or os.environ.get(
        "FACTORY_OUTPUT_DIR", "datasets/digit_cards"
    )
    num_images = int(os.environ.get("FACTORY_NUM_IMAGES", num_images or 500))
    val_ratio = float(os.environ.get("FACTORY_VAL_RATIO", 0.2))

    # 类别筛选：支持 GUI 传入的 FACTORY_SELECTED_CLASSES
    _sel_env = os.environ.get("FACTORY_SELECTED_CLASSES", "").strip()
    if _sel_env:
        selected_digits = [int(d) for d in _sel_env.split(",") if d.strip().isdigit()]
    else:
        selected_digits = list(range(10))  # 默认全部 0-9

    if not selected_digits:
        print("⚠️ 没有可生成的类别，请检查选中项。")
        return

    # 重建 class_id 映射（局部从 0 开始）
    active_class_names = [str(d) for d in selected_digits]
    digit_to_class_id = {d: i for i, d in enumerate(selected_digits)}

    for sub in [
        "train/images",
        "train/labels",
        "val/images",
        "val/labels",
        "visualized_samples",
    ]:
        os.makedirs(f"{output_dir}/{sub}", exist_ok=True)

    # 真实背景图片列表
    bg_dir = os.environ.get("FACTORY_BG_DIR", "").strip()
    bg_images: list[str] = []
    if bg_dir and os.path.isdir(bg_dir):
        import glob

        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
            bg_images.extend(glob.glob(os.path.join(bg_dir, ext)))
        if bg_images:
            print(f"🌄 已加载 {len(bg_images)} 张真实背景图片")

    print(
        f"🃏 正在启动【数字牌 v1.0】生成引擎… 共 {num_images} 张，将生成 {len(selected_digits)} 类"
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
                bg_val = random.randint(100, 180)
                img = np.full((img_size, img_size, 3), bg_val, dtype=np.uint8)
                img = _add_noise(img, sigma=8.0)
        else:
            bg_val = random.randint(100, 180)
            img = np.full((img_size, img_size, 3), bg_val, dtype=np.uint8)
            img = _add_noise(img, sigma=8.0)

        # 2. 随机放置 1-5 张数字牌
        num_objects = random.randint(1, 5)
        labels: list[str] = []

        for _ in range(num_objects):
            digit = random.choice(selected_digits)
            class_id = digit_to_class_id[digit]
            card_w = random.randint(60, 160)
            card_h = int(card_w * random.uniform(0.9, 1.4))
            card_img = _draw_card(digit, card_w, card_h)

            # 旋转
            angle = random.uniform(-25, 25)
            card_img, _ = _rotate_card(card_img, angle)

            # 随机位置（允许部分出界产生截断样本）
            px = random.randint(-card_w // 4, img_size - card_w // 4 * 3)
            py = random.randint(-card_h // 4, img_size - card_h // 4 * 3)

            # 剪裁到画布内的有效区域
            src_x1 = max(0, -px)
            src_y1 = max(0, -py)
            src_x2 = min(card_w, img_size - px)
            src_y2 = min(card_h, img_size - py)

            dst_x1 = max(0, px)
            dst_y1 = max(0, py)
            dst_x2 = dst_x1 + (src_x2 - src_x1)
            dst_y2 = dst_y1 + (src_y2 - src_y1)

            if src_x2 <= src_x1 or src_y2 <= src_y1:
                continue

            # 混合（卡片非背景色区域叠加）
            region = card_img[src_y1:src_y2, src_x1:src_x2]
            gray_region = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
            mask = gray_region != 128  # 128 为旋转填充色
            roi = img[dst_y1:dst_y2, dst_x1:dst_x2]
            roi[mask] = region[mask]
            img[dst_y1:dst_y2, dst_x1:dst_x2] = roi

            # bbox
            actual_w = dst_x2 - dst_x1
            actual_h = dst_y2 - dst_y1
            if actual_w > 10 and actual_h > 10:
                cx_n = (dst_x1 + actual_w / 2) / img_size
                cy_n = (dst_y1 + actual_h / 2) / img_size
                w_n = actual_w / img_size
                h_n = actual_h / img_size
                labels.append(f"{class_id} {cx_n:.6f} {cy_n:.6f} {w_n:.6f} {h_n:.6f}")

        # 3. 全局轻微模糊
        if random.random() < 0.2:
            img = cv2.GaussianBlur(img, (3, 3), 0)

        # 4. 保存前5张带框预览
        if i < 5:
            vis = img.copy()
            for lb in labels:
                parts = lb.split()
                cid_v = int(parts[0])
                cx_n, cy_n, w_n, h_n = map(float, parts[1:])
                ix = int(cx_n * img_size)
                iy = int(cy_n * img_size)
                iw = int(w_n * img_size)
                ih = int(h_n * img_size)
                cv2.rectangle(
                    vis,
                    (ix - iw // 2, iy - ih // 2),
                    (ix + iw // 2, iy + ih // 2),
                    (0, 255, 0),
                    2,
                )
                cv2.putText(
                    vis,
                    active_class_names[cid_v],
                    (ix - iw // 2, iy - ih // 2 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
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
        for k, v in enumerate(active_class_names):
            f.write(f"  {k}: {v}\n")

    preview_path = os.path.abspath(f"{output_dir}/visualized_samples")
    print(f"✅ 生成完成！预览图路径: {preview_path}")


if __name__ == "__main__":
    generate_digit_card_dataset()
