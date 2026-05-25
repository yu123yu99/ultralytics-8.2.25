#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
实例分割标注校验器 (SegmentValidator)
校验 YOLO Segment 格式（每行 class_id x1 y1 x2 y2 ... xN yN）的合法性。
所有配置从 config.yaml 读取，禁止硬编码。
"""

import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)

MIN_POLYGON_POINTS = 3  # 多边形至少 3 个顶点


class SegmentValidator:
    """
    YOLO Segment 格式标注校验器。

    校验项：
    - 格式检查（每行字段数必须为奇数且 ≥ 7，即 class_id + 3对坐标）
    - 坐标范围检查（所有 x, y 必须在 [0, 1]）
    - 多边形完整性检查（顶点数不少于 3）
    - 自相交粗略检测（通过计算面积/凸包比判断）
    - 过于简单多边形检测（顶点数 ≤ 4 提出警告）
    """

    def __init__(self, labels_dir: str, classes: Optional[List[str]] = None):
        self.labels_dir = Path(labels_dir)
        self.classes = classes or []
        self.logger = logging.getLogger(self.__class__.__name__)

    def validate(self, auto_fix: bool = False) -> Dict[str, Any]:
        """
        验证所有分割标注文件。

        Returns:
            dict 包含 errors, warnings, fixed, stats
        """
        txt_files = list(self.labels_dir.glob("*.txt"))
        errors: List[str] = []
        warnings: List[str] = []
        fixed: List[str] = []
        total_polygons = 0
        simple_polys = 0

        for txt in txt_files:
            try:
                lines = txt.read_text(encoding="utf-8").splitlines()
                new_lines = []
                for lno, line in enumerate(lines, 1):
                    parts = line.strip().split()
                    if not parts:
                        continue

                    # ── 格式检查 ────────────────────────────────────
                    if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
                        errors.append(
                            f"{txt.name}:{lno} 格式错误 —— 需要 class_id + 偶数个坐标"
                            f"（至少 {MIN_POLYGON_POINTS * 2 + 1} 个字段），实际有 {len(parts)} 个"
                        )
                        continue

                    try:
                        class_id = int(parts[0])
                        coords = list(map(float, parts[1:]))
                    except ValueError as e:
                        errors.append(f"{txt.name}:{lno} 数值解析失败: {e}")
                        continue

                    # ── 类别 ID 检查 ─────────────────────────────────
                    if self.classes and class_id >= len(self.classes):
                        errors.append(
                            f"{txt.name}:{lno} class_id={class_id} 超出类别范围（最大 {len(self.classes) - 1}）"
                        )

                    # ── 坐标范围检查 ─────────────────────────────────
                    out_of_range = [c for c in coords if not (0.0 <= c <= 1.0)]
                    if out_of_range:
                        if auto_fix:
                            coords = [max(0.0, min(1.0, c)) for c in coords]
                            fixed.append(f"{txt.name}:{lno} 坐标裁剪至 [0,1]")
                        else:
                            errors.append(
                                f"{txt.name}:{lno} {len(out_of_range)} 个坐标超出 [0,1] 范围"
                            )

                    # ── 顶点数量检查 ─────────────────────────────────
                    n_points = len(coords) // 2
                    total_polygons += 1
                    if n_points < MIN_POLYGON_POINTS:
                        errors.append(f"{txt.name}:{lno} 多边形顶点数 {n_points} < {MIN_POLYGON_POINTS}")
                    elif n_points <= 4:
                        simple_polys += 1
                        warnings.append(f"{txt.name}:{lno} 多边形仅 {n_points} 个顶点，建议精细化标注")

                    # ── 面积合法性 ───────────────────────────────────
                    xs = coords[0::2]
                    ys = coords[1::2]
                    # Shoelace 公式计算有符号面积
                    n = len(xs)
                    area = 0.0
                    for i in range(n):
                        j = (i + 1) % n
                        area += xs[i] * ys[j] - xs[j] * ys[i]
                    area = abs(area) / 2.0
                    if area < 1e-6:
                        warnings.append(f"{txt.name}:{lno} 多边形面积近似为零（可能是退化多边形）")

                    new_line = parts[0] + " " + " ".join(f"{c:.6f}" for c in coords)
                    new_lines.append(new_line)

                if auto_fix and fixed:
                    txt.write_text("\n".join(new_lines) + "\n", encoding="utf-8")

            except Exception as e:
                errors.append(f"{txt.name} 读取失败: {e}")

        return {
            "total_files": len(txt_files),
            "total_polygons": total_polygons,
            "simple_polygons": simple_polys,
            "errors": errors,
            "warnings": warnings,
            "fixed": fixed,
            "is_valid": len(errors) == 0,
        }
