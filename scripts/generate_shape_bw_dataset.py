#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
纯形状（仅按形状分类）数据集生成器 v2.0 — 扩展版

类别共 17 种，形状以随机颜色绘制，
但 YOLO 标注类别**只有形状名**，与颜色无关。
适合训练"只需要识别形状、不关心颜色"的目标检测器。
"""
from __future__ import annotations

import sys
# Windows GBK 终端兼容：强制子进程 stdout 使用 UTF-8
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import math
import os
import random
import sys
from pathlib import Path

# ── 数据集工厂元数据协议 ──────────────────────────────────────────
DATASET_META = {
    "display_name": "纯形状（仅形状分类，17类）v2.0",
    "description":  (
        "共17类几何形状，形状以随机彩色绘制，"
        "但标注仅按形状名分类（与颜色无关）。"
        "不需要的形状可在 GUI 中取消勾选。"
    ),
    "classes": [
        "circle",           # 01 圆形
        "ellipse",          # 02 椭圆
        "square",           # 03 正方形
        "rectangle",        # 04 长方形
        "triangle",         # 05 正三角形
        "right_triangle",   # 06 直角三角形
        "diamond",          # 07 菱形
        "trapezoid",        # 08 梯形
        "parallelogram",    # 09 平行四边形
        "pentagon",         # 10 正五边形
        "hexagon",          # 11 正六边形
        "heptagon",         # 12 正七边形
        "octagon",          # 13 正八边形
        "decagon",          # 14 正十边形
        "star5",            # 15 五角星
        "star6",            # 16 六角星
        "cross",            # 17 十字形
    ],
    "params": {},
}

try:
    import cv2
    import numpy as np
except ImportError:
    print("❌ 错误：缺少依赖库。请执行：pip install opencv-python numpy")
    sys.exit(1)

# ── 随机颜色表（BGR，与标注无关）────────────────────────────────
_COLORS_BGR = [
    (0,   0,   220),   # 红
    (0,   200, 0  ),   # 绿
    (220, 0,   0  ),   # 蓝
    (0,   220, 220),   # 黄
    (200, 0,   200),   # 紫
    (0,   160, 255),   # 橙
    (255, 180, 0  ),   # 青
    (120, 80,  255),   # 粉红
    (80,  220, 180),   # 薄荷绿
    (255, 200, 100),   # 天蓝
    (30,  160, 255),   # 金黄
    (255, 80,  80 ),   # 蔚蓝
]


def _rand_color() -> tuple[int, int, int]:
    base = list(random.choice(_COLORS_BGR))
    return tuple(int(max(0, min(255, v + random.randint(-35, 35)))) for v in base)


# ── 各形状绘制函数 ────────────────────────────────────────────────

def _regular_polygon_pts(cx: int, cy: int, r: int,
                         sides: int, angle_deg: float = 0.0) -> "np.ndarray":
    pts = []
    for i in range(sides):
        a = math.radians(angle_deg + i * 360 / sides)
        pts.append([int(cx + r * math.cos(a)), int(cy + r * math.sin(a))])
    return np.array(pts, dtype=np.int32)


def _star_pts(cx: int, cy: int, r_out: int, r_in: int,
              points: int, angle_deg: float = 0.0) -> "np.ndarray":
    """生成多角星顶点（内外半径交替）。"""
    pts = []
    for i in range(points * 2):
        r = r_out if i % 2 == 0 else r_in
        a = math.radians(angle_deg + i * 180 / points)
        pts.append([int(cx + r * math.cos(a)), int(cy + r * math.sin(a))])
    return np.array(pts, dtype=np.int32)


def _draw_shape(layer: "np.ndarray", cls_name: str,
                ox: int, oy: int, size: int,
                angle: float, color: tuple) -> None:
    """在 layer 上绘制形状，不会修改 layer 以外的内容。"""
    img_h, img_w = layer.shape[:2]

    if cls_name == "circle":
        cv2.circle(layer, (ox, oy), size, color, -1)

    elif cls_name == "ellipse":
        rx = size
        ry = max(10, int(size * random.uniform(0.45, 0.75)))
        cv2.ellipse(layer, (ox, oy), (rx, ry), angle, 0, 360, color, -1)

    elif cls_name == "square":
        pts = _regular_polygon_pts(ox, oy, size, 4, angle + 45)
        cv2.fillPoly(layer, [pts], color)

    elif cls_name == "rectangle":
        rx = size
        ry = max(20, int(size * random.uniform(0.45, 0.70)))
        # 旋转矩形
        rect = cv2.boxPoints(((ox, oy), (rx * 2, ry * 2), angle))
        cv2.fillPoly(layer, [rect.astype(np.int32)], color)

    elif cls_name == "triangle":
        pts = _regular_polygon_pts(ox, oy, size, 3, angle + 90)
        cv2.fillPoly(layer, [pts], color)

    elif cls_name == "right_triangle":
        half = size
        pts = np.array([
            [ox - half, oy + half],
            [ox + half, oy + half],
            [ox - half, oy - half],
        ], dtype=np.float32)
        M   = cv2.getRotationMatrix2D((ox, oy), angle, 1)
        pts = cv2.transform(pts.reshape(1, -1, 2), M).reshape(-1, 2).astype(np.int32)
        cv2.fillPoly(layer, [pts], color)

    elif cls_name == "diamond":
        pts = _regular_polygon_pts(ox, oy, size, 4, angle)
        cv2.fillPoly(layer, [pts], color)

    elif cls_name == "trapezoid":
        top_half = max(10, int(size * random.uniform(0.35, 0.55)))
        bottom   = size
        h        = int(size * 0.8)
        pts = np.array([
            [-top_half, -h // 2],
            [ top_half, -h // 2],
            [ bottom,    h // 2],
            [-bottom,    h // 2],
        ], dtype=np.float32)
        M   = cv2.getRotationMatrix2D((0, 0), angle, 1)
        pts = cv2.transform(pts.reshape(1, -1, 2), M).reshape(-1, 2)
        pts[:, 0] += ox
        pts[:, 1] += oy
        cv2.fillPoly(layer, [pts.astype(np.int32)], color)

    elif cls_name == "parallelogram":
        skew = int(size * 0.45)
        h    = int(size * 0.65)
        pts = np.array([
            [-size + skew, -h],
            [ size + skew, -h],
            [ size - skew,  h],
            [-size - skew,  h],
        ], dtype=np.float32)
        M   = cv2.getRotationMatrix2D((0, 0), angle, 1)
        pts = cv2.transform(pts.reshape(1, -1, 2), M).reshape(-1, 2)
        pts[:, 0] += ox
        pts[:, 1] += oy
        cv2.fillPoly(layer, [pts.astype(np.int32)], color)

    elif cls_name == "pentagon":
        pts = _regular_polygon_pts(ox, oy, size, 5, angle + 90)
        cv2.fillPoly(layer, [pts], color)

    elif cls_name == "hexagon":
        pts = _regular_polygon_pts(ox, oy, size, 6, angle)
        cv2.fillPoly(layer, [pts], color)

    elif cls_name == "heptagon":
        pts = _regular_polygon_pts(ox, oy, size, 7, angle + 90)
        cv2.fillPoly(layer, [pts], color)

    elif cls_name == "octagon":
        pts = _regular_polygon_pts(ox, oy, size, 8, angle + 22.5)
        cv2.fillPoly(layer, [pts], color)

    elif cls_name == "decagon":
        pts = _regular_polygon_pts(ox, oy, size, 10, angle + 18)
        cv2.fillPoly(layer, [pts], color)

    elif cls_name == "star5":
        r_in = max(8, int(size * 0.40))
        pts  = _star_pts(ox, oy, size, r_in, 5, angle - 90)
        cv2.fillPoly(layer, [pts], color)

    elif cls_name == "star6":
        r_in = max(8, int(size * 0.45))
        pts  = _star_pts(ox, oy, size, r_in, 6, angle)
        cv2.fillPoly(layer, [pts], color)

    elif cls_name == "cross":
        arm = max(8, size // 3)
        cross_pts = np.array([
            [-arm,  -size], [ arm,  -size],
            [ arm,  -arm ], [ size, -arm ],
            [ size,  arm ], [ arm,   arm ],
            [ arm,   size], [-arm,   size],
            [-arm,   arm ], [-size,  arm ],
            [-size, -arm ], [-arm,  -arm ],
        ], dtype=np.float32)
        M   = cv2.getRotationMatrix2D((0, 0), angle, 1)
        pts = cv2.transform(cross_pts.reshape(1, -1, 2), M).reshape(-1, 2)
        pts[:, 0] += ox
        pts[:, 1] += oy
        cv2.fillPoly(layer, [pts.astype(np.int32)], color)


def _motion_blur(img: "np.ndarray", degree: int = 8,
                 angle: float = 45.0) -> "np.ndarray":
    M      = cv2.getRotationMatrix2D((degree / 2, degree / 2), angle, 1)
    kernel = np.diag(np.ones(degree))
    kernel = cv2.warpAffine(kernel, M, (degree, degree)) / degree
    return cv2.filter2D(img, -1, kernel)


def _load_bg_images(bg_dir: str) -> list[str]:
    import glob
    if not bg_dir:
        return []
    paths: list[str] = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
        paths.extend(glob.glob(str(Path(bg_dir) / "**" / ext), recursive=True))
    return paths


def _noise_bg(img_size: int) -> "np.ndarray":
    base = random.randint(20, 65)
    img  = np.random.randint(
        max(0, base - 15), min(255, base + 15),
        (img_size, img_size, 3), dtype=np.uint8)
    # 暗角
    cx, cy = img_size // 2, img_size // 2
    Y, X   = np.ogrid[:img_size, :img_size]
    dist   = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
    vign   = np.clip(1.0 - dist / (img_size * 0.8), 0.35, 1.0)
    return (img * vign[:, :, np.newaxis]).astype(np.uint8)


# ── 主生成函数 ───────────────────────────────────────────────────

def generate_shape_only_dataset(
    output_dir: str | None = None,
    num_images:  int | None = None,
    img_size:    int = 640,
) -> None:
    """
    17类纯形状数据集生成器（颜色随机，标注仅区分形状）。

    环境变量（由数据集工厂 GUI 注入）：
      FACTORY_OUTPUT_DIR       输出目录
      FACTORY_NUM_IMAGES       生成总数
      FACTORY_VAL_RATIO        验证集比例
      FACTORY_SELECTED_CLASSES 逗号分隔的选中形状名称
      FACTORY_BG_DIR           真实背景目录（可选）
    """
    output_dir = output_dir or os.environ.get(
        "FACTORY_OUTPUT_DIR", "datasets/shape_only_v2")
    num_images   = int(os.environ.get("FACTORY_NUM_IMAGES",   str(num_images or 500)))
    val_ratio    = float(os.environ.get("FACTORY_VAL_RATIO",  "0.2"))

    ALL_CLASSES = DATASET_META["classes"]
    _sel_env    = os.environ.get("FACTORY_SELECTED_CLASSES", "").strip()
    if _sel_env:
        selected = set(_sel_env.split(","))
        classes  = [c for c in ALL_CLASSES if c in selected]
        if not classes:
            print("⚠️  筛选后没有匹配类别，退出。")
            return
    else:
        classes = list(ALL_CLASSES)

    for sub in ("train/images", "train/labels",
                 "val/images",   "val/labels",
                 "visualized_samples"):
        os.makedirs(f"{output_dir}/{sub}", exist_ok=True)

    bg_dir    = os.environ.get("FACTORY_BG_DIR", "").strip()
    bg_images = _load_bg_images(bg_dir)

    val_start = int(num_images * (1.0 - val_ratio))

    print(f"🏁 纯形状生成器 v2.0 启动 — {len(classes)} 类形状")
    print(f"   类别: {classes}")
    print(f"   输出: {output_dir}  总数: {num_images}  验证: {val_ratio:.0%}")

    for i in range(num_images):
        split = "val" if i >= val_start else "train"

        # 背景
        if bg_images:
            bg = cv2.imread(random.choice(bg_images))
            img = cv2.resize(bg, (img_size, img_size)) if bg is not None else _noise_bg(img_size)
            if bg is not None:
                img = cv2.GaussianBlur(img, (3, 3), 0)
        else:
            img = _noise_bg(img_size)

        # 干扰线
        for _ in range(random.randint(3, 8)):
            c = random.randint(30, 75)
            cv2.line(img,
                     (random.randint(0, img_size), random.randint(0, img_size)),
                     (random.randint(0, img_size), random.randint(0, img_size)),
                     (c, c, c), 1)

        # 绘制目标
        num_objects = random.randint(1, 5)
        labels: list[str] = []

        for _ in range(num_objects):
            cls_name = random.choice(classes)
            class_id = classes.index(cls_name)
            size     = random.randint(38, int(img_size * 0.18))
            ox       = random.randint(size + 2, img_size - size - 2)
            oy       = random.randint(size + 2, img_size - size - 2)
            angle    = random.uniform(0, 360)
            color    = _rand_color()

            layer = np.zeros_like(img)
            _draw_shape(layer, cls_name, ox, oy, size, angle, color)

            mask = cv2.cvtColor(layer, cv2.COLOR_BGR2GRAY) > 0
            img[mask] = layer[mask]

            # 宽松的 bbox（外接矩形）
            nz = cv2.findNonZero(mask.astype(np.uint8))
            if nz is not None and len(nz) > 10:
                x1, y1, bw, bh = cv2.boundingRect(nz)
                x2, y2 = x1 + bw, y1 + bh
                bw = x2 - x1
                bh = y2 - y1
                if bw > 15 and bh > 15:
                    labels.append(
                        f"{class_id} "
                        f"{(x1 + bw / 2) / img_size:.6f} "
                        f"{(y1 + bh / 2) / img_size:.6f} "
                        f"{bw / img_size:.6f} "
                        f"{bh / img_size:.6f}"
                    )

        # 运动模糊（20% 概率）
        if random.random() < 0.2:
            img = _motion_blur(img,
                               degree=random.randint(4, 10),
                               angle=random.uniform(0, 360))

        # 保存
        fname = f"img_{i:05d}"
        cv2.imwrite(f"{output_dir}/{split}/images/{fname}.jpg", img)
        with open(f"{output_dir}/{split}/labels/{fname}.txt", "w") as f:
            f.write("\n".join(labels))

        # 可视化样本（前 10 张）
        if i < 10:
            vis = img.copy()
            for lb in labels:
                parts = lb.split()
                cid   = int(parts[0])
                cx_n, cy_n, bw_n, bh_n = map(float, parts[1:])
                ix = int(cx_n * img_size)
                iy = int(cy_n * img_size)
                iw = int(bw_n * img_size)
                ih = int(bh_n * img_size)
                cv2.rectangle(vis,
                               (ix - iw // 2, iy - ih // 2),
                               (ix + iw // 2, iy + ih // 2),
                               (0, 230, 255), 2)
                cv2.putText(vis, classes[cid],
                            (ix - iw // 2, max(0, iy - ih // 2 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                            (0, 230, 255), 1, cv2.LINE_AA)
            cv2.imwrite(
                f"{output_dir}/visualized_samples/check_{i:03d}.jpg", vis)

        if (i + 1) % 100 == 0:
            print(f"进度: {i + 1}/{num_images}")

    # data.yaml
    yaml_lines = [
        f"path: {Path(output_dir).resolve()}",
        "train: train/images",
        "val:   val/images",
        f"nc: {len(classes)}",
        "names:",
    ] + [f"  {k}: {v}" for k, v in enumerate(classes)]
    (Path(output_dir) / "data.yaml").write_text(
        "\n".join(yaml_lines) + "\n", encoding="utf-8")

    preview_dir = Path(output_dir) / "visualized_samples"
    print(f"✅ 生成完成！类别: {classes}")
    print(f"   预览图路径: {preview_dir}")


if __name__ == "__main__":
    generate_shape_only_dataset()
