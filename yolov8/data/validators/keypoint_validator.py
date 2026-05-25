#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
关键点标注校验器 (KeypointValidator)
校验 YOLO Pose 格式（每行 class_id cx cy bw bh kp1x kp1y kp1v ... kpNx kpNy kpNv）的合法性。
所有配置从 config.yaml 读取，禁止硬编码。
"""

import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)


class KeypointValidator:
    """
    YOLO Pose/Keypoint 格式标注校验器。

    YOLO 关键点格式（每行）：
        class_id  cx cy bw bh  kp1x kp1y kp1v  kp2x kp2y kp2v  ...  kpNx kpNy kpNv

    校验项：
    - 字段数合法性检查（应为 5 + num_kpts * 3）
    - BBox 坐标范围检查（cx, cy, bw, bh ∈ [0,1]）
    - 关键点坐标范围检查（kpx, kpy ∈ [0,1]）
    - 关键点可见性值检查（kpv ∈ {0, 1, 2}）
    - 全遮挡关键点检测（所有点 v==0 时告警）
    """

    # 可见性值定义（同 YOLO Pose 规范）
    VISIBILITY_ABSENT = 0
    VISIBILITY_OCCLUDED = 1
    VISIBILITY_VISIBLE = 2

    def __init__(
        self,
        labels_dir: str,
        num_keypoints: int = 17,
        classes: Optional[List[str]] = None,
    ):
        """
        Args:
            labels_dir:     标签目录
            num_keypoints:  每个实例的关键点数量（COCO 人体为 17）
        """
        self.labels_dir = Path(labels_dir)
        self.num_keypoints = num_keypoints
        self.classes = classes or []
        self.logger = logging.getLogger(self.__class__.__name__)

    def validate(self, auto_fix: bool = False) -> Dict[str, Any]:
        """
        验证所有关键点标注文件。

        Returns:
            dict 包含 errors, warnings, fixed, stats
        """
        expected_fields = 5 + self.num_keypoints * 3

        txt_files = list(self.labels_dir.glob("*.txt"))
        errors: List[str] = []
        warnings: List[str] = []
        fixed: List[str] = []
        total_instances = 0
        all_occluded_count = 0

        for txt in txt_files:
            try:
                lines = txt.read_text(encoding="utf-8").splitlines()
                new_lines: List[str] = []

                for lno, line in enumerate(lines, 1):
                    parts = line.strip().split()
                    if not parts:
                        continue

                    # ── 字段数检查 ──────────────────────────────────
                    if len(parts) != expected_fields:
                        errors.append(
                            f"{txt.name}:{lno} 字段数错误 —— "
                            f"期望 {expected_fields} 个字段（对应 {self.num_keypoints} 个关键点），"
                            f"实际 {len(parts)} 个"
                        )
                        continue

                    try:
                        class_id = int(parts[0])
                        bbox = list(map(float, parts[1:5]))
                        kpts_flat = list(map(float, parts[5:]))
                    except ValueError as e:
                        errors.append(f"{txt.name}:{lno} 数值解析失败: {e}")
                        continue

                    total_instances += 1

                    # ── 类别 ID 检查 ─────────────────────────────────
                    if self.classes and class_id >= len(self.classes):
                        errors.append(f"{txt.name}:{lno} class_id={class_id} 超出类别范围")

                    # ── BBox 检查 ────────────────────────────────────
                    cx, cy, bw, bh = bbox
                    if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 <= bw <= 1 and 0 <= bh <= 1):
                        if auto_fix:
                            bbox = [max(0.0, min(1.0, v)) for v in bbox]
                            fixed.append(f"{txt.name}:{lno} BBox 坐标裁剪")
                        else:
                            errors.append(f"{txt.name}:{lno} BBox 坐标超出 [0,1]")

                    # ── 关键点检查 ────────────────────────────────────
                    n_visible = 0
                    for ki in range(self.num_keypoints):
                        offset = ki * 3
                        kpx = kpts_flat[offset]
                        kpy = kpts_flat[offset + 1]
                        kpv = kpts_flat[offset + 2]

                        # 可见性值
                        if int(round(kpv)) not in (0, 1, 2):
                            warnings.append(
                                f"{txt.name}:{lno} 关键点 {ki+1} 可见性值 {kpv} 不合法（应为 0/1/2）"
                            )

                        # 坐标范围（仅可见或遮挡时校验）
                        if kpv > 0:
                            n_visible += 1
                            if not (0 <= kpx <= 1 and 0 <= kpy <= 1):
                                if auto_fix:
                                    kpts_flat[offset] = max(0.0, min(1.0, kpx))
                                    kpts_flat[offset + 1] = max(0.0, min(1.0, kpy))
                                    fixed.append(f"{txt.name}:{lno} kp{ki+1} 坐标裁剪")
                                else:
                                    errors.append(
                                        f"{txt.name}:{lno} 关键点 {ki+1} 坐标超出 [0,1]"
                                    )

                    if n_visible == 0:
                        all_occluded_count += 1
                        warnings.append(f"{txt.name}:{lno} 该实例所有关键点均为遮挡/缺失状态")

                    # 重新构建行
                    bbox_str = " ".join(f"{v:.6f}" for v in bbox)
                    kpts_str = " ".join(f"{v:.6f}" for v in kpts_flat)
                    new_lines.append(f"{class_id} {bbox_str} {kpts_str}")

                if auto_fix and fixed:
                    txt.write_text("\n".join(new_lines) + "\n", encoding="utf-8")

            except Exception as e:
                errors.append(f"{txt.name} 读取失败: {e}")

        return {
            "total_files": len(txt_files),
            "total_instances": total_instances,
            "all_occluded_instances": all_occluded_count,
            "num_keypoints_expected": self.num_keypoints,
            "errors": errors,
            "warnings": warnings,
            "fixed": fixed,
            "is_valid": len(errors) == 0,
        }
