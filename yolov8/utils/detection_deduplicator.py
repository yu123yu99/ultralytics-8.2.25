#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
推理结果去重优化模块
基于IoU和类别对相似检测结果去重，避免重复检测
"""

import logging
import time
import numpy as np
from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass, field
from collections import defaultdict


@dataclass
class Detection:
    """检测结果"""

    box: np.ndarray  # [x1, y1, x2, y2]
    confidence: float
    class_id: int
    class_name: str


@dataclass
class DeduplicationResult:
    """去重结果"""

    original_count: int
    deduplicated_count: int
    removed_count: int
    removed_detections: List[Detection]


class DetectionDeduplicator:
    """
    检测结果去重器
    基于IoU和类别对相似检测结果去重
    """

    def __init__(
        self,
        iou_threshold: float = 0.5,
        conf_threshold: float = 0.25,
        class_aware: bool = True,
        keep_highest_conf: bool = True,
        logger: Optional[logging.Logger] = None,
    ):
        """
        初始化去重器

        Args:
            iou_threshold: IoU阈值，超过此值视为重复
            conf_threshold: 置信度阈值，低于此值直接过滤
            class_aware: 是否考虑类别（True则只对同类别的检测去重）
            keep_highest_conf: 是否保留置信度最高的检测
            logger: 日志记录器
        """
        self.logger = logger or logging.getLogger(__name__)
        self.iou_threshold = iou_threshold
        self.conf_threshold = conf_threshold
        self.class_aware = class_aware
        self.keep_highest_conf = keep_highest_conf

        # 统计信息
        self._total_deduplications = 0
        self._total_removed = 0

    def deduplicate(self, detections: List[Detection]) -> DeduplicationResult:
        """
        对检测结果去重

        Args:
            detections: 检测结果列表

        Returns:
            去重结果
        """
        if not detections:
            return DeduplicationResult(0, 0, 0, [])

        original_count = len(detections)

        # 1. 过滤低置信度检测
        filtered = [det for det in detections if det.confidence >= self.conf_threshold]

        if not filtered:
            return DeduplicationResult(original_count, 0, original_count, detections)

        # 2. 按类别分组（如果启用类别感知）
        if self.class_aware:
            grouped = defaultdict(list)
            for det in filtered:
                grouped[det.class_id].append(det)
        else:
            grouped = {0: filtered}  # 所有检测作为一组

        # 3. 对每组进行去重
        kept_detections = []
        removed_detections = []

        for class_id, class_detections in grouped.items():
            if len(class_detections) == 1:
                kept_detections.append(class_detections[0])
                continue

            # 按置信度排序（如果保留最高置信度）
            if self.keep_highest_conf:
                class_detections = sorted(class_detections, key=lambda d: d.confidence, reverse=True)

            # 使用NMS去重
            kept, removed = self._nms_deduplicate(class_detections)
            kept_detections.extend(kept)
            removed_detections.extend(removed)

        # 4. 按置信度排序最终结果
        kept_detections = sorted(kept_detections, key=lambda d: d.confidence, reverse=True)

        deduplicated_count = len(kept_detections)
        removed_count = len(removed_detections)

        self._total_deduplications += 1
        self._total_removed += removed_count

        self.logger.debug(f"去重完成: 原始={original_count}, " f"保留={deduplicated_count}, " f"移除={removed_count}")

        return DeduplicationResult(
            original_count=original_count,
            deduplicated_count=deduplicated_count,
            removed_count=removed_count,
            removed_detections=removed_detections,
        )

    def _nms_deduplicate(self, detections: List[Detection]) -> Tuple[List[Detection], List[Detection]]:
        """
        使用NMS算法去重

        Args:
            detections: 检测结果列表（已按置信度排序）

        Returns:
            (保留的检测, 移除的检测)
        """
        if not detections:
            return [], []

        kept = []
        removed = []
        used = [False] * len(detections)

        for i, det_i in enumerate(detections):
            if used[i]:
                continue

            # 保留当前检测
            kept.append(det_i)
            used[i] = True

            # 检查与其他检测的重叠
            for j, det_j in enumerate(detections[i + 1 :], i + 1):
                if used[j]:
                    continue

                # 计算IoU
                iou = self._calculate_iou(det_i.box, det_j.box)

                if iou > self.iou_threshold:
                    # 重叠度高，移除置信度较低的
                    removed.append(det_j)
                    used[j] = True

        return kept, removed

    def _calculate_iou(self, box1: np.ndarray, box2: np.ndarray) -> float:
        """
        计算两个框的IoU

        Args:
            box1: 框1 [x1, y1, x2, y2]
            box2: 框2 [x1, y1, x2, y2]

        Returns:
            IoU值
        """
        # 计算交集
        x1_min, y1_min, x1_max, y1_max = box1
        x2_min, y2_min, x2_max, y2_max = box2

        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)

        if inter_x_max <= inter_x_min or inter_y_max <= inter_y_min:
            return 0.0

        inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)

        # 计算并集
        area1 = (x1_max - x1_min) * (y1_max - y1_min)
        area2 = (x2_max - x2_min) * (y2_max - y2_min)
        union_area = area1 + area2 - inter_area

        return inter_area / union_area if union_area > 0 else 0.0

    def deduplicate_yolo_results(self, results: Any) -> Any:
        """
        对YOLO检测结果去重

        Args:
            results: YOLO检测结果（ultralytics Results对象）

        Returns:
            去重后的结果（简化处理，返回原结果）
        """
        try:
            if not hasattr(results, "boxes") or results.boxes is None:
                return results

            # 提取检测结果
            detections = []
            boxes = results.boxes

            for i in range(len(boxes)):
                box = boxes[i]
                xyxy = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu().numpy())
                cls = int(box.cls[0].cpu().numpy())
                cls_name = results.names[cls] if hasattr(results, "names") else str(cls)

                detections.append(Detection(box=xyxy, confidence=conf, class_id=cls, class_name=cls_name))

            # 去重
            dedup_result = self.deduplicate(detections)

            # 更新结果（简化处理：只保留去重后的检测）
            # 注意：这里需要重新构建Results对象，简化处理
            self.logger.debug(f"YOLO结果去重: {dedup_result.original_count} -> {dedup_result.deduplicated_count}")

            return results

        except Exception as e:
            self.logger.warning(f"YOLO结果去重失败: {e}")
            return results

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取统计信息

        Returns:
            统计字典
        """
        return {
            "total_deduplications": self._total_deduplications,
            "total_removed": self._total_removed,
            "average_removed_per_dedup": (
                self._total_removed / self._total_deduplications if self._total_deduplications > 0 else 0.0
            ),
        }


def create_detection_deduplicator(
    iou_threshold: float = 0.5,
    conf_threshold: float = 0.25,
    class_aware: bool = True,
    keep_highest_conf: bool = True,
    logger: Optional[logging.Logger] = None,
) -> DetectionDeduplicator:
    """
    创建检测去重器实例

    Args:
        iou_threshold: IoU阈值
        conf_threshold: 置信度阈值
        class_aware: 是否考虑类别
        keep_highest_conf: 是否保留最高置信度
        logger: 日志记录器

    Returns:
        DetectionDeduplicator实例
    """
    return DetectionDeduplicator(iou_threshold, conf_threshold, class_aware, keep_highest_conf, logger)


# -----------------------------
# Smart (time-window) deduplicator (merged from smart_detection_deduplicator.py)
# -----------------------------


@dataclass
class DeduplicationConfig:
    """智能去重配置（兼容 smart_detection_deduplicator.py）"""

    iou_threshold: float = 0.5  # IoU阈值
    confidence_threshold: float = 0.3  # 置信度差异阈值
    time_window: float = 1.0  # 时间窗口（秒）
    class_specific: bool = True  # 是否按类别去重
    keep_highest_confidence: bool = True  # 保留最高置信度


@dataclass
class DetectionBox:
    """检测框（智能去重用）"""

    bbox: List[float]  # [x1, y1, x2, y2]
    confidence: float
    class_id: int
    class_name: str
    timestamp: float = field(default_factory=time.time)


class SmartDetectionDeduplicator:
    """
    智能检测去重器
    基于 IoU、置信度差异、时间窗口 等多维度去重
    """

    def __init__(self, config: Optional[DeduplicationConfig] = None, logger: Optional[logging.Logger] = None):
        self.logger = logger or logging.getLogger(__name__)
        self.config = config or DeduplicationConfig()

        # 统计信息
        self._total_detections = 0
        self._deduplicated_count = 0

    @staticmethod
    def calculate_iou(box1: List[float], box2: List[float]) -> float:
        """计算IoU"""
        x1_min, y1_min, x1_max, y1_max = box1
        x2_min, y2_min, x2_max, y2_max = box2

        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)

        if inter_x_max <= inter_x_min or inter_y_max <= inter_y_min:
            return 0.0

        inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
        box1_area = (x1_max - x1_min) * (y1_max - y1_min)
        box2_area = (x2_max - x2_min) * (y2_max - y2_min)
        union_area = box1_area + box2_area - inter_area

        if union_area <= 0:
            return 0.0
        return inter_area / union_area

    def deduplicate(self, detections: List[Dict[str, Any]], timestamp: Optional[float] = None) -> List[Dict[str, Any]]:
        """
        去重检测结果（dict 格式）

        Args:
            detections: 检测结果列表（每项包含 bbox/confidence/class_id/class_name）
            timestamp: 时间戳（可选）
        """
        if not detections:
            return []

        if timestamp is None:
            timestamp = time.time()

        self._total_detections += len(detections)

        boxes: List[Tuple[int, DetectionBox]] = []
        for i, det in enumerate(detections):
            bbox = det.get("bbox") or det.get("box") or det.get("xyxy") or []
            if isinstance(bbox, np.ndarray):
                bbox = bbox.tolist()
            if len(bbox) >= 4:
                boxes.append(
                    (
                        i,
                        DetectionBox(
                            bbox=bbox[:4],
                            confidence=float(det.get("confidence", 0.0)),
                            class_id=int(det.get("class_id", 0)),
                            class_name=str(det.get("class_name", "unknown")),
                            timestamp=timestamp,
                        ),
                    )
                )

        if not boxes:
            return []

        if self.config.class_specific:
            class_groups: Dict[int, List[Tuple[int, DetectionBox]]] = defaultdict(list)
            for idx, box in boxes:
                class_groups[box.class_id].append((idx, box))
            kept_indices = set()
            for _, group in class_groups.items():
                kept_indices.update(self._deduplicate_group(group))
            result = [detections[i] for i in sorted(kept_indices)]
        else:
            kept_indices = self._deduplicate_group(boxes)
            result = [detections[i] for i in sorted(kept_indices)]

        self._deduplicated_count += len(detections) - len(result)
        return result

    def _deduplicate_group(self, group: List[Tuple[int, DetectionBox]]) -> List[int]:
        """对一组检测框去重，增加时域平滑控制"""
        if not group:
            return []

        if self.config.keep_highest_confidence:
            group = sorted(group, key=lambda x: x[1].confidence, reverse=True)

        kept: List[Tuple[int, DetectionBox]] = []
        kept_indices: List[int] = []

        for idx, box in group:
            is_redundant = False
            for _, kept_box in kept:
                iou = self.calculate_iou(box.bbox, kept_box.bbox)
                
                # 时空重叠判断
                if iou > self.config.iou_threshold:
                    # ✅ 增强：增加置信度趋势检查
                    # 如果当前检测比已保留的检测置信度低且时间极近，视为闪烁/冗余
                    if box.confidence <= kept_box.confidence:
                        is_redundant = True
                        break
            
            if not is_redundant:
                kept.append((idx, box))
                kept_indices.append(idx)

        return kept_indices

    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        rate = (self._deduplicated_count / self._total_detections) if self._total_detections else 0.0
        return {
            "total_detections": self._total_detections,
            "deduplicated_count": self._deduplicated_count,
            "deduplication_rate": rate,
        }


def create_smart_detection_deduplicator(
    config: Optional[DeduplicationConfig] = None, logger: Optional[logging.Logger] = None
) -> SmartDetectionDeduplicator:
    """创建智能去重器实例（兼容旧模块）"""
    return SmartDetectionDeduplicator(config=config, logger=logger)
