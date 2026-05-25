#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
标注偏见与热图分析模块 (AnnotationHeatmap)
分析数据集中所有标注框的空间分布，生成热图，并给出偏见检测报告。
输出 PNG 热图文件或 numpy 数组，供 GUI 展示使用。
所有参数从 config.yaml 读取，禁止硬编码。
"""

import logging
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class AnnotationHeatmap:
    """
    标注框空间分布热图生成器。

    核心功能：
    1. 读取 YOLO 格式标签，统计所有框的中心坐标分布
    2. 生成高斯核平滑热图（最大值归一化）
    3. 检测中心偏见、边缘偏见等分布问题
    4. 输出 PNG 热图文件，支持 GUI 直接加载
    """

    def __init__(self, labels_dir: str, cfg: Any = None):
        from yolov8.utils.config_manager import ConfigManager
        self.labels_dir = Path(labels_dir)
        self.cfg = cfg or ConfigManager()
        self.logger = logging.getLogger(self.__class__.__name__)

    def compute_heatmap(
        self,
        canvas_size: int = 512,
        sigma: int = 15,
        class_filter: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        计算标注框的中心坐标分布热图。

        Args:
            canvas_size:   热图边长（像素），默认 512
            sigma:         高斯平滑 sigma
            class_filter:  只分析该 class_id，None 则分析所有类别

        Returns:
            dict 包含:
              - heatmap_bgr: np.ndarray (canvas_size, canvas_size, 3)
              - center_bias: float  中心区域（中间 50%）的标注占比
              - edge_bias: float    四边 20% 区域的标注占比
              - horizontal_bias: float   水平偏（右侧-左侧比例差）
              - vertical_bias: float     垂直偏（底部-顶部比例差）
              - total_annotations: int
        """
        txt_files = list(self.labels_dir.glob("*.txt"))
        centers_x: List[float] = []
        centers_y: List[float] = []
        total = 0

        for txt in txt_files:
            try:
                lines = txt.read_text(encoding="utf-8").splitlines()
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cid = int(parts[0])
                    if class_filter is not None and cid != class_filter:
                        continue
                    cx, cy = float(parts[1]), float(parts[2])
                    centers_x.append(cx)
                    centers_y.append(cy)
                    total += 1
            except Exception as e:
                self.logger.warning(f"读取标签失败 {txt.name}: {e}")

        if total == 0:
            blank = np.zeros((canvas_size, canvas_size, 3), dtype=np.uint8)
            return {
                "heatmap_bgr": blank,
                "center_bias": 0.0,
                "edge_bias": 0.0,
                "horizontal_bias": 0.0,
                "vertical_bias": 0.0,
                "total_annotations": 0,
            }

        # ── 创建密度矩阵 ──────────────────────────────────────
        density = np.zeros((canvas_size, canvas_size), dtype=np.float32)
        for cx, cy in zip(centers_x, centers_y):
            px = int(np.clip(cx * canvas_size, 0, canvas_size - 1))
            py = int(np.clip(cy * canvas_size, 0, canvas_size - 1))
            density[py, px] += 1.0

        # ── 高斯平滑 ──────────────────────────────────────────
        blurred = cv2.GaussianBlur(density, (0, 0), sigmaX=sigma, sigmaY=sigma)
        blurred_max = blurred.max()
        if blurred_max > 0:
            blurred = blurred / blurred_max  # 归一化到 [0, 1]

        # ── 转换为彩色热图 ────────────────────────────────────
        heatmap_gray = (blurred * 255).astype(np.uint8)
        heatmap_color = cv2.applyColorMap(heatmap_gray, cv2.COLORMAP_JET)

        # ── 偏见分析 ──────────────────────────────────────────
        centers_arr = np.array(list(zip(centers_x, centers_y)), dtype=np.float32)

        # 中心偏见：中间 50% 区域
        center_mask = (
            (centers_arr[:, 0] >= 0.25) & (centers_arr[:, 0] <= 0.75) &
            (centers_arr[:, 1] >= 0.25) & (centers_arr[:, 1] <= 0.75)
        )
        center_bias = float(center_mask.mean())

        # 边缘偏见：四边 20% 区域
        edge_mask = (
            (centers_arr[:, 0] < 0.2) | (centers_arr[:, 0] > 0.8) |
            (centers_arr[:, 1] < 0.2) | (centers_arr[:, 1] > 0.8)
        )
        edge_bias = float(edge_mask.mean())

        # 水平偏见：右侧 vs 左侧
        right_ratio = float((centers_arr[:, 0] > 0.5).mean())
        horizontal_bias = right_ratio - 0.5  # 正值=右偏，负值=左偏

        # 垂直偏见：底部 vs 顶部
        bottom_ratio = float((centers_arr[:, 1] > 0.5).mean())
        vertical_bias = bottom_ratio - 0.5  # 正值=底偏，负值=顶偏

        # ── 在热图上叠加文字信息 ──────────────────────────────
        overlay = heatmap_color.copy()
        info_lines = [
            f"Total Boxes: {total}",
            f"Center Bias: {center_bias:.1%}",
            f"Edge Bias:   {edge_bias:.1%}",
        ]
        y0 = 18
        for i, text in enumerate(info_lines):
            cv2.putText(overlay, text, (8, y0 + i * 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        return {
            "heatmap_bgr": overlay,
            "center_bias": center_bias,
            "edge_bias": edge_bias,
            "horizontal_bias": horizontal_bias,
            "vertical_bias": vertical_bias,
            "total_annotations": total,
        }

    def save_heatmap(self, output_path: str, canvas_size: int = 512, sigma: int = 15) -> str:
        """保存热图到文件，返回保存路径。"""
        result = self.compute_heatmap(canvas_size=canvas_size, sigma=sigma)
        cv2.imwrite(output_path, result["heatmap_bgr"])
        self.logger.info(f"热图已保存至: {output_path}")
        return output_path

    def generate_report(self) -> str:
        """生成文字偏见报告。"""
        r = self.compute_heatmap()
        lines = [
            "=== 标注空间分布偏见分析报告 ===",
            f"总标注框数: {r['total_annotations']}",
            "",
            f"中心区域密度（中间50%）: {r['center_bias']:.1%}"
            + ("  ⚠️ 存在中心偏见（>70%）" if r['center_bias'] > 0.7 else "  ✅ 正常"),
            f"边缘区域密度（四边20%）: {r['edge_bias']:.1%}"
            + ("  ⚠️ 存在边缘偏见（>30%）" if r['edge_bias'] > 0.3 else "  ✅ 正常"),
            f"水平偏差（右-左）: {r['horizontal_bias']:+.1%}"
            + ("  ⚠️ 偏差过大" if abs(r['horizontal_bias']) > 0.15 else "  ✅ 正常"),
            f"垂直偏差（底-顶）: {r['vertical_bias']:+.1%}"
            + ("  ⚠️ 偏差过大" if abs(r['vertical_bias']) > 0.15 else "  ✅ 正常"),
        ]
        if r['center_bias'] > 0.7:
            lines.append("\n建议: 增加偏角、边缘位置目标的图片采集。")
        return "\n".join(lines)
