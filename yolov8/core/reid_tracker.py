#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolov8/core/reid_tracker.py — 跨镜 Re-ID 目标追踪融合引擎

职责：
  - 为每个摄像头维护独立的 DeepSORT 局部 track ID
  - 使用轻量级外观特征（颜色直方图 + 宽高比）进行跨镜匹配
  - 当同一目标从摄像头 A 出现在摄像头 B 时，赋予一致的"全局 ID（GID）"
  - 提供 GID 地图查询接口供 GUI / 下游逻辑使用

依赖：仅 numpy + opencv-python（不引入 Qt / torchreid 等重量级依赖）
严禁在此模块引入任何 Qt / GUI 依赖。
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ── 距离阈值 ──────────────────────────────────────────────────────────────────
_FEATURE_DIM = 32          # 外观特征向量维度（颜色直方图分箱数）
_MATCH_THRESHOLD = 0.35    # 余弦距离阈值（< 此值认为是同一人）
_MAX_AGE_SEC = 10.0        # 超时未见目标后从候选库移除（秒）
_MIN_HITS = 2              # 目标至少被连续追踪 N 帧后才纳入跨镜候选


# ── 数据结构 ─────────────────────────────────────────────────────────────────

@dataclass
class TrackedObject:
    """来自某个摄像头的已追踪目标。"""
    cam_id: int
    local_track_id: int
    class_name: str
    bbox: Tuple[int, int, int, int]   # (x1, y1, x2, y2)
    feature: np.ndarray               # 外观特征向量
    last_seen: float = field(default_factory=time.time)
    hit_count: int = 1
    global_id: Optional[int] = None   # 跨镜全局 ID

    @property
    def key(self) -> Tuple[int, int]:
        return (self.cam_id, self.local_track_id)

    def is_stale(self, now: float) -> bool:
        return (now - self.last_seen) > _MAX_AGE_SEC


# ── Re-ID 特征提取 ────────────────────────────────────────────────────────────

def extract_appearance_feature(
    frame: np.ndarray,
    bbox: Tuple[int, int, int, int],
) -> np.ndarray:
    """
    从帧图像中裁取目标区域，提取轻量级外观特征向量。

    特征组成：
      - HSV 颜色直方图（上身/下身分别采样，各 H×S 16+8 箱 = 24 维）
      - 归一化宽高比 (1 维)
      - 归一化面积 (1 维)
    总计 50 维轻量特征，余弦相似度匹配。

    Args:
        frame: BGR 帧图像
        bbox:  (x1, y1, x2, y2)

    Returns:
        np.ndarray (float32, shape=(_FEATURE_DIM,))，已 L2 归一化
    """
    try:
        import cv2

        h_frame, w_frame = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(w_frame, x2); y2 = min(h_frame, y2)
        if x2 <= x1 or y2 <= y1:
            return np.zeros(_FEATURE_DIM, dtype=np.float32)

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return np.zeros(_FEATURE_DIM, dtype=np.float32)

        # 分成上半身 / 下半身
        mid_y = (y2 - y1) // 2
        crops = [crop[:mid_y], crop[mid_y:]]
        hist_feats = []
        for part in crops:
            if part.size == 0:
                hist_feats.extend([0.0] * 16)
                continue
            hsv = cv2.cvtColor(part, cv2.COLOR_BGR2HSV)
            # H 通道 8 箱 + S 通道 8 箱
            h_hist = cv2.calcHist([hsv], [0], None, [8], [0, 180]).flatten()
            s_hist = cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten()
            combined = np.concatenate([h_hist, s_hist]).astype(np.float32)
            norm = np.linalg.norm(combined)
            if norm > 0:
                combined /= norm
            hist_feats.extend(combined.tolist())

        # 宽高比 & 面积（归一化）
        w_obj = (x2 - x1) / max(w_frame, 1)
        h_obj = (y2 - y1) / max(h_frame, 1)
        ratio = (x2 - x1) / max((y2 - y1), 1)

        feat = np.array(hist_feats + [w_obj, h_obj, ratio, 0.0], dtype=np.float32)
        # 确保维度一致
        feat = feat[:_FEATURE_DIM]
        if len(feat) < _FEATURE_DIM:
            feat = np.pad(feat, (0, _FEATURE_DIM - len(feat)))

        norm = np.linalg.norm(feat)
        if norm > 0:
            feat /= norm
        return feat

    except Exception as exc:
        logger.debug(f"[ReID] 特征提取失败: {exc}")
        return np.zeros(_FEATURE_DIM, dtype=np.float32)


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """计算两个 L2 归一化向量的余弦距离（范围 [0, 2]，0 最相似）。"""
    dot = float(np.dot(a, b))
    return 1.0 - dot


# ── 跨镜 Re-ID 引擎 ──────────────────────────────────────────────────────────

class CrossCameraReID:
    """
    轻量级跨镜目标重识别引擎（无需 GPU / torchreid）。

    核心逻辑：
      1. 每路摄像头本地 YOLO 推理产生 (local_track_id, bbox, frame) -> 调用 update()
      2. 对新出现的目标，与"全局候选库"中所有其他摄像头的历史目标比较特征距离
      3. 距离低于阈值则分配同一个全局 GID，否则分配新 GID
      4. 过期目标（超时未见）自动清理

    使用示例::

        reid = CrossCameraReID()

        # 在每帧检测回调中（每路摄像头）
        gid = reid.update(
            cam_id=0,
            local_track_id=5,
            class_name="person",
            bbox=(100, 200, 180, 400),
            frame=bgr_frame,
        )
        print(f"全局 ID: {gid}")
    """

    def __init__(self) -> None:
        self._objects: Dict[Tuple[int, int], TrackedObject] = {}  # key → TrackedObject
        self._gid_counter = 0
        self._event_callbacks: List = []

    def register_callback(self, cb) -> None:
        """注册跨镜事件回调 cb(cam_from, cam_to, class_name, gid)。"""
        self._event_callbacks.append(cb)

    def update(
        self,
        cam_id: int,
        local_track_id: int,
        class_name: str,
        bbox: Tuple[int, int, int, int],
        frame: np.ndarray,
    ) -> int:
        """
        更新目标状态，返回全局 GID。

        Args:
            cam_id:         摄像头编号
            local_track_id: 本地 DeepSORT track id
            class_name:     检测类别名
            bbox:           (x1, y1, x2, y2)
            frame:          当前帧 BGR 图像

        Returns:
            全局 GID（int）
        """
        now = time.time()
        self._cleanup(now)

        key = (cam_id, local_track_id)
        feat = extract_appearance_feature(frame, bbox)

        if key in self._objects:
            # 已追踪目标：更新特征（指数平滑）和时间戳
            obj = self._objects[key]
            obj.feature = 0.7 * obj.feature + 0.3 * feat
            norm = np.linalg.norm(obj.feature)
            if norm > 0:
                obj.feature /= norm
            obj.last_seen = now
            obj.bbox = bbox
            old_hits = obj.hit_count
            obj.hit_count += 1
            if old_hits < _MIN_HITS and obj.hit_count >= _MIN_HITS:
                self._try_match_cross_camera(obj, now)
            return obj.global_id or self._assign_new_gid(obj)
        else:
            # 新目标：建立档案
            obj = TrackedObject(
                cam_id=cam_id,
                local_track_id=local_track_id,
                class_name=class_name,
                bbox=bbox,
                feature=feat,
                last_seen=now,
            )
            self._objects[key] = obj

            # 若目标在本摄像达到最低命中次数，尝试跨镜匹配 (例如 _MIN_HITS = 1 的特殊情况)
            if obj.hit_count >= _MIN_HITS:
                self._try_match_cross_camera(obj, now)

            return obj.global_id or self._assign_new_gid(obj)

    def get_global_id(self, cam_id: int, local_track_id: int) -> Optional[int]:
        return self._objects.get((cam_id, local_track_id), None) and \
               self._objects[(cam_id, local_track_id)].global_id

    def get_all_objects(self) -> List[TrackedObject]:
        return list(self._objects.values())

    def get_cross_camera_groups(self) -> Dict[int, List[TrackedObject]]:
        """
        返回已识别为同一目标的跨镜分组。
        {gid: [obj_cam0, obj_cam1, ...]}
        """
        groups: Dict[int, List[TrackedObject]] = {}
        for obj in self._objects.values():
            if obj.global_id is not None:
                groups.setdefault(obj.global_id, []).append(obj)
        return {gid: objs for gid, objs in groups.items() if len(objs) > 1}

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _try_match_cross_camera(self, new_obj: TrackedObject, now: float) -> None:
        """尝试在其他摄像头的候选库中匹配 new_obj，若命中则共享 GID。"""
        best_dist = _MATCH_THRESHOLD
        best_obj: Optional[TrackedObject] = None

        for key, candidate in self._objects.items():
            if candidate.cam_id == new_obj.cam_id:
                continue  # 同一摄像头不做跨镜匹配
            if candidate.global_id is None:
                continue
            if candidate.class_name != new_obj.class_name:
                continue
            if candidate.is_stale(now):
                continue

            dist = cosine_distance(new_obj.feature, candidate.feature)
            if dist < best_dist:
                best_dist = dist
                best_obj = candidate

        if best_obj is not None:
            # 命中：共享全局 GID
            new_obj.global_id = best_obj.global_id
            logger.info(
                f"[ReID] 跨镜匹配成功: cam{best_obj.cam_id}→cam{new_obj.cam_id} "
                f"GID={new_obj.global_id} ({new_obj.class_name}) dist={best_dist:.3f}"
            )
            for cb in self._event_callbacks:
                try:
                    cb(best_obj.cam_id, new_obj.cam_id, new_obj.class_name, new_obj.global_id)
                except Exception:
                    pass
        else:
            self._assign_new_gid(new_obj)

    def _assign_new_gid(self, obj: TrackedObject) -> int:
        if obj.global_id is None:
            self._gid_counter += 1
            obj.global_id = self._gid_counter
        return obj.global_id

    def _cleanup(self, now: float) -> None:
        """清理超时未见目标。"""
        stale_keys = [k for k, v in self._objects.items() if v.is_stale(now)]
        for k in stale_keys:
            del self._objects[k]


__all__ = ["CrossCameraReID", "extract_appearance_feature"]
