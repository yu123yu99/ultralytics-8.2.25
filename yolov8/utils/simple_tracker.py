#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简单目标跟踪器
Simple Object Tracker

功能:
- 基于IoU的目标跟踪
- 自动分配track_id
- 目标生命周期管理
"""

import numpy as np
from typing import List, Dict, Optional, Tuple


_DEFAULT_IOU_THRESHOLD = 0.3
_DEFAULT_MAX_AGE = 30
_DEFAULT_FRAME_RATE = 30.0


def _config_value(key: str, default):
    try:
        from yolov8.utils.config import get_config

        cfg = get_config()
        if hasattr(cfg, "get"):
            return cfg.get(key, default=default)
    except Exception:
        return default
    return default


class SimpleTracker:
    """简单的目标跟踪器 (基于IoU匹配)"""
    
    def __init__(
        self,
        iou_threshold: Optional[float] = None,
        max_age: Optional[int] = None,
        frame_rate: Optional[float] = None,
    ):
        """
        初始化跟踪器
        
        Args:
            iou_threshold: IoU匹配阈值
            max_age: 目标最大消失帧数
        """
        self.iou_threshold = float(
            iou_threshold
            if iou_threshold is not None
            else _config_value("tracking.simple_tracker.iou_threshold", _DEFAULT_IOU_THRESHOLD)
        )
        self.max_age = int(
            max_age if max_age is not None else _config_value("tracking.simple_tracker.max_age", _DEFAULT_MAX_AGE)
        )
        self.frame_rate = float(
            frame_rate
            if frame_rate is not None
            else _config_value("tracking.simple_tracker.frame_rate", _DEFAULT_FRAME_RATE)
        )
        if not 0 <= self.iou_threshold <= 1:
            raise ValueError("iou_threshold must be between 0 and 1")
        if self.max_age < 0:
            raise ValueError("max_age must be greater than or equal to 0")
        if self.frame_rate <= 0:
            raise ValueError("frame_rate must be greater than 0")
        
        # 跟踪状态
        self.tracks: Dict[int, Dict] = {}  # {track_id: track_info}
        self.next_track_id = 1
        self.frame_count = 0
        
    def update(self, detections: List[Dict]) -> List[Dict]:
        """
        更新跟踪器
        
        Args:
            detections: 检测结果列表,每个包含 {bbox, confidence, class_id, label}
            
        Returns:
            添加了track_id的检测结果
        """
        self._validate_detections(detections)
        self.frame_count += 1
        
        # 如果没有现有轨迹,直接初始化
        if not self.tracks:
            return self._initialize_tracks(detections)
            
        # 匹配检测框和现有轨迹
        matched_pairs, unmatched_detections, unmatched_tracks = self._match_detections_to_tracks(detections)
        
        # 更新匹配的轨迹
        updated_detections: Dict[int, Dict] = {}
        for det_idx, track_id in matched_pairs:
            detection = detections[det_idx]
            detection['track_id'] = track_id
            
            # 更新轨迹信息
            self.tracks[track_id]['bbox'] = detection['bbox']
            self.tracks[track_id]['class_key'] = self._class_key(detection)
            self.tracks[track_id]['last_seen'] = self.frame_count
            self.tracks[track_id]['age'] += 1
            
            # 计算速度 (简化)
            current_position = self._position_array(detection.get('position_3d'))
            previous_position = self.tracks[track_id].get('position_3d')
            if current_position is not None and previous_position is not None:
                dt = 1.0 / self.frame_rate
                velocity = (current_position - previous_position) / dt
                detection['velocity'] = velocity
                self.tracks[track_id]['velocity'] = velocity
                
            if current_position is not None:
                self.tracks[track_id]['position_3d'] = current_position
                
            updated_detections[det_idx] = detection
            
        # 为未匹配的检测创建新轨迹
        for det_idx in unmatched_detections:
            detection = detections[det_idx]
            track_id = self.next_track_id
            self.next_track_id += 1
            
            detection['track_id'] = track_id
            
            # 创建新轨迹
            position = self._position_array(detection.get('position_3d'))
            self.tracks[track_id] = {
                'bbox': detection['bbox'],
                'class_key': self._class_key(detection),
                'last_seen': self.frame_count,
                'age': 1,
                'position_3d': position,
                'velocity': np.zeros(3)
            }
            
            detection['velocity'] = np.zeros(3)
            updated_detections[det_idx] = detection
            
        # 删除过期的轨迹
        self._remove_old_tracks(unmatched_tracks)
        
        return [updated_detections[index] for index in range(len(detections))]
        
    def _initialize_tracks(self, detections: List[Dict]) -> List[Dict]:
        """初始化轨迹"""
        updated_detections = []
        
        for detection in detections:
            track_id = self.next_track_id
            self.next_track_id += 1
            
            detection['track_id'] = track_id
            detection['velocity'] = np.zeros(3)
            position = self._position_array(detection.get('position_3d'))
            
            self.tracks[track_id] = {
                'bbox': detection['bbox'],
                'class_key': self._class_key(detection),
                'last_seen': self.frame_count,
                'age': 1,
                'position_3d': position,
                'velocity': np.zeros(3)
            }
            
            updated_detections.append(detection)
            
        return updated_detections
        
    def _match_detections_to_tracks(self, detections: List[Dict]) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """
        匹配检测框和轨迹
        
        Returns:
            (matched_pairs, unmatched_detections, unmatched_tracks)
        """
        if not detections or not self.tracks:
            return [], list(range(len(detections))), list(self.tracks.keys())
            
        # 计算IoU矩阵
        iou_matrix = np.zeros((len(detections), len(self.tracks)))
        track_ids = list(self.tracks.keys())
        
        for i, detection in enumerate(detections):
            det_bbox = detection['bbox']
            detection_class = self._class_key(detection)
            for j, track_id in enumerate(track_ids):
                track_class = self.tracks[track_id].get('class_key')
                if (
                    detection_class is not None
                    and track_class is not None
                    and detection_class != track_class
                ):
                    continue
                track_bbox = self.tracks[track_id]['bbox']
                iou_matrix[i, j] = self._calculate_iou(det_bbox, track_bbox)
                
        # 贪婪匹配
        matched_pairs = []
        unmatched_detections = list(range(len(detections)))
        unmatched_tracks = track_ids.copy()
        
        while True:
            # 找到最大IoU
            max_iou = np.max(iou_matrix) if iou_matrix.size > 0 else 0
            
            if max_iou < self.iou_threshold:
                break
                
            # 找到最大IoU的位置
            max_idx = np.unravel_index(np.argmax(iou_matrix), iou_matrix.shape)
            det_idx, track_idx = max_idx
            
            # 添加匹配
            matched_pairs.append((det_idx, track_ids[track_idx]))
            
            # 移除已匹配的
            if det_idx in unmatched_detections:
                unmatched_detections.remove(det_idx)
            if track_ids[track_idx] in unmatched_tracks:
                unmatched_tracks.remove(track_ids[track_idx])
                
            # 将已匹配的行列设为0
            iou_matrix[det_idx, :] = 0
            iou_matrix[:, track_idx] = 0
            
        return matched_pairs, unmatched_detections, unmatched_tracks
        
    def _calculate_iou(self, bbox1: Tuple, bbox2: Tuple) -> float:
        """
        计算两个边界框的IoU
        
        Args:
            bbox1, bbox2: (x1, y1, x2, y2)
            
        Returns:
            IoU值
        """
        x1_1, y1_1, x2_1, y2_1 = self._validate_bbox(bbox1)
        x1_2, y1_2, x2_2, y2_2 = self._validate_bbox(bbox2)
        
        # 计算交集
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i < x1_i or y2_i < y1_i:
            return 0.0
            
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        
        # 计算并集
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        if union == 0:
            return 0.0
            
        return intersection / union

    @classmethod
    def _validate_detections(cls, detections: List[Dict]) -> None:
        for detection in detections:
            if "bbox" not in detection:
                raise ValueError("bbox is required for every detection")
            detection["bbox"] = cls._validate_bbox(detection["bbox"])
            if "position_3d" in detection:
                cls._position_array(detection.get("position_3d"))

    @staticmethod
    def _validate_bbox(bbox: Tuple) -> Tuple[float, float, float, float]:
        try:
            values = tuple(float(value) for value in bbox)
        except (TypeError, ValueError):
            raise ValueError("bbox must contain four numeric coordinates") from None

        if len(values) != 4:
            raise ValueError("bbox must contain four numeric coordinates")

        x1, y1, x2, y2 = values
        if x2 <= x1 or y2 <= y1:
            raise ValueError("bbox must satisfy x2 > x1 and y2 > y1")
        return x1, y1, x2, y2

    @staticmethod
    def _position_array(position) -> Optional[np.ndarray]:
        if position is None:
            return None
        array = np.asarray(position, dtype=float)
        if array.shape != (3,):
            raise ValueError("position_3d must contain three numeric values")
        return array

    @staticmethod
    def _class_key(detection: Dict) -> Optional[Tuple[str, object]]:
        class_id = detection.get("class_id")
        if class_id is not None:
            return "class_id", class_id
        for name in ("label", "class_name"):
            value = detection.get(name)
            if value not in (None, ""):
                return "class_name", str(value).casefold()
        return None
        
    def _remove_old_tracks(self, unmatched_tracks: List[int]):
        """删除过期的轨迹"""
        for track_id in unmatched_tracks:
            if track_id in self.tracks:
                age_since_seen = self.frame_count - self.tracks[track_id]['last_seen']
                if age_since_seen > self.max_age:
                    del self.tracks[track_id]
                    
    def reset(self):
        """重置跟踪器"""
        self.tracks.clear()
        self.next_track_id = 1
        self.frame_count = 0
        
    def get_active_tracks(self) -> Dict[int, Dict]:
        """获取活跃的轨迹"""
        return self.tracks.copy()
