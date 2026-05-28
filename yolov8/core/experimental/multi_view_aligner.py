#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Multi-Camera Global Aligner (预研模块)
负责将多个相机的局部检测坐标映射到统一的全局平面 (BEV)。
"""

import numpy as np
from typing import Dict, List, Any, Optional

class BEVAligner:
    """鸟瞰图 (BEV) 坐标对齐器"""
    
    def __init__(self):
        # 存储各相机的透视变换矩阵 (Homography)
        self.camera_matrices = {}
        # 跨视图目标池
        self.global_tracks = {}

    def register_camera(self, camera_id: str, matrix: np.ndarray):
        """为特定相机注册变换矩阵"""
        self.camera_matrices[camera_id] = matrix

    def project_to_global(self, camera_id: str, local_coords: List[float]) -> Optional[np.ndarray]:
        """将局部坐标变换为全局坐标"""
        if camera_id not in self.camera_matrices:
            return None
            
        if len(local_coords) < 2:
            return None

        m = self.camera_matrices[camera_id]
        # local_coords: [x, y]
        try:
            p = np.array([float(local_coords[0]), float(local_coords[1]), 1.0])
        except (TypeError, ValueError):
            return None
        projected = m @ p
        if projected[2] == 0 or not np.isfinite(projected).all():
            return None
        return projected[:2] / projected[2]

    @staticmethod
    def _coerce_box(box: Any) -> Optional[List[float]]:
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            return None
        try:
            values = [float(v) for v in box]
        except (TypeError, ValueError):
            return None
        if not np.isfinite(values).all() or values[2] <= values[0] or values[3] <= values[1]:
            return None
        return values

    def update_global_scene(self, scene_data: Dict[str, List[Dict[str, Any]]]):
        """
        全量同步接口
        scene_data: { "cam_01": [{"id": 1, "box": [...]}, ...], "cam_02": [...] }
        """
        output = []
        for cam_id, detections in scene_data.items():
            for det in detections:
                box = self._coerce_box(det.get("box"))
                if box is None:
                    continue
                # 使用框底部中点作为足迹坐标进行映射
                foot_x = (box[0] + box[2]) / 2
                foot_y = box[3]
                global_pos = self.project_to_global(cam_id, [foot_x, foot_y])
                
                if global_pos is not None:
                    output.append({
                        "global_id": f"{cam_id}_{det.get('id')}",
                        "pos": global_pos.tolist(),
                        "class": det.get("class")
                    })
        return output

# 单例或由 Orchestrator 管理
bev_aligner = BEVAligner()
