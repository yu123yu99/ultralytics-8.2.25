#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolov8/core/map_fusion_engine.py — CAD 地图目标融合引擎

职责：
  - 维护每台摄像头在地图上的标定位置（像素坐标）与视角参数
  - 将各摄像头检测到的目标（归一化坐标）映射到地图平面
  - 输出标准化的地图目标列表，供 GUI 渲染

严禁引入任何 GUI / Qt 依赖。
"""
from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class CameraConfig:
    """单台摄像头的地图标定参数。"""
    cam_id: int
    # 摄像头在地图图像上的位置（像素坐标，归一化 [0,1]）
    map_x: float = 0.5
    map_y: float = 0.5
    # 摄像头水平视场角（度）
    fov_h: float = 90.0
    # 摄像头朝向（从正北顺时针，度）
    heading: float = 0.0
    # 摄像头有效监控半径（地图归一化距离）
    range_radius: float = 0.2
    # 摄像头名称
    label: str = ""


@dataclass
class MapTarget:
    """在地图平面上的目标投影。"""
    cam_id: int
    class_name: str
    conf: float
    # 地图归一化坐标
    map_x: float
    map_y: float
    # 时间戳
    ts: float = field(default_factory=time.time)


class MapFusionEngine:
    """
    CAD 地图目标融合引擎（线程安全）。

    工作原理：
      1. 每台摄像头在地图上有一个标定锚点（map_x, map_y）和朝向 heading
      2. 目标在画面中 bbox_cx（检测中心横坐标 [0,1]）决定其在地图上的偏转角度
         偏转角 = heading + (bbox_cx - 0.5) * fov_h
      3. 距离由 bbox_cy（纵坐标，越靠近图像中心距离越近，可近似对应 range_radius）
      4. 最终输出 (map_x, map_y) 供 UI 绘制目标点

    标定越精准，投影越准确；若未标定，则默认在摄像头锚点附近散点。
    """

    def __init__(self) -> None:
        self._cameras: Dict[int, CameraConfig] = {}
        self._targets: List[MapTarget] = []
        self._lock = threading.Lock()
        self._target_ttl = 2.0   # 目标在地图上保留 2 秒

    # ------------------------------------------------------------------
    # 摄像头标定 API
    # ------------------------------------------------------------------

    def set_camera(self, cfg: CameraConfig) -> None:
        """注册或更新摄像头标定参数。"""
        with self._lock:
            self._cameras[cfg.cam_id] = cfg
        logger.info(f"[MapFusion] 摄像头 {cfg.cam_id} 标定: "
                    f"pos=({cfg.map_x:.2f},{cfg.map_y:.2f}) "
                    f"heading={cfg.heading}° fov={cfg.fov_h}°")

    def get_cameras(self) -> List[CameraConfig]:
        with self._lock:
            return list(self._cameras.values())

    def remove_camera(self, cam_id: int) -> None:
        with self._lock:
            self._cameras.pop(cam_id, None)

    # ------------------------------------------------------------------
    # 目标融合 API
    # ------------------------------------------------------------------

    def update_detections(self, cam_id: int, detections: List[Dict]) -> None:
        """
        接收一帧检测结果，将目标投影到地图平面。

        Args:
            cam_id: 摄像头 ID
            detections: List[{"class_name":str, "conf":float, "bbox":[x1,y1,x2,y2] (norm)}]
        """
        with self._lock:
            cam = self._cameras.get(cam_id)
            # 过期目标清理
            now = time.time()
            self._targets = [t for t in self._targets
                             if now - t.ts < self._target_ttl and t.cam_id != cam_id]

            for det in detections:
                bbox = det.get("bbox", [0.4, 0.4, 0.6, 0.6])
                bbox_cx = (bbox[0] + bbox[2]) / 2
                bbox_cy = (bbox[1] + bbox[3]) / 2

                if cam is not None:
                    mx, my = self._project(cam, bbox_cx, bbox_cy)
                else:
                    # 未标定时散布在图像中心附近
                    mx = 0.5 + (bbox_cx - 0.5) * 0.1
                    my = 0.5 + (bbox_cy - 0.5) * 0.1

                self._targets.append(MapTarget(
                    cam_id=cam_id,
                    class_name=det.get("class_name", "?"),
                    conf=float(det.get("conf", 0.0)),
                    map_x=max(0.0, min(1.0, mx)),
                    map_y=max(0.0, min(1.0, my)),
                    ts=now,
                ))

    def get_targets(self) -> List[MapTarget]:
        """返回当前所有活跃目标（自动清理过期记录）。"""
        with self._lock:
            now = time.time()
            self._targets = [t for t in self._targets if now - t.ts < self._target_ttl]
            return list(self._targets)

    # ------------------------------------------------------------------
    # 几何投影
    # ------------------------------------------------------------------

    def _project(self, cam: CameraConfig, bbox_cx: float, bbox_cy: float) -> Tuple[float, float]:
        """
        利用摄像头 FOV 和朝向，将画面归一化坐标投影到地图平面。

        水平偏转：bbox_cx 在 [0,1] 中心 0.5 对应正前方
        距离估计：bbox_cy 越大（目标越靠近图像底部）距离越近
        """
        # 偏转角度（弧度）
        angle_deg = cam.heading + (bbox_cx - 0.5) * cam.fov_h
        angle_rad = math.radians(angle_deg)

        # 距离比例（bbox_cy 越大越靠近）
        dist = cam.range_radius * (1.5 - bbox_cy)   # 简单线性估计

        # 从摄像头锚点按角度和距离偏移（屏幕坐标系：Y 轴向下）
        dx = math.sin(angle_rad) * dist
        dy = -math.cos(angle_rad) * dist  # 正前方即 -Y 方向（往上走）

        return cam.map_x + dx, cam.map_y + dy


__all__ = ["CameraConfig", "MapTarget", "MapFusionEngine"]
