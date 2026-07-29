#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
时空知识图谱 (Spatio-Temporal Knowledge Graph)
将视觉检测结果转化为长周期的实体状态流。
"""

import time
from typing import Dict, List, Any, Tuple
from yolov8.utils.common.standardized_logger import get_logger

logger = get_logger(__name__)


class EntityNode:
    """图谱中的实体节点"""

    def __init__(self, entity_id: str, label: str):
        self.id = entity_id
        self.label = label
        self.footprints: List[Dict[str, Any]] = []  # {timestamp, location, camera_id}
        self.attributes: Dict[str, Any] = {}
        self.last_seen = time.time()

    def add_footprint(self, location: Tuple[float, float], camera_id: str):
        self.footprints.append(
            {"timestamp": time.time(), "location": location, "camera_id": camera_id}
        )
        self.last_seen = time.time()


class KnowledgeGraph:
    """视觉语义关联引擎"""

    def __init__(self, drift_threshold: float = 300.0):
        self.entities: Dict[str, EntityNode] = {}
        self.drift_threshold = drift_threshold  # 5分钟未见则视为实体消失

    def update_with_detections(self, camera_id: str, detections: List[Dict[str, Any]]):
        """用新的检测结果更新图谱"""
        now = time.time()

        for det in detections:
            obj_id = det.get("id", "unknown")
            if obj_id == "unknown":
                continue

            label = det.get("name", "object")
            box = det.get("box", [0, 0, 0, 0])
            center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)

            if obj_id not in self.entities:
                self.entities[obj_id] = EntityNode(obj_id, label)
                # ✅ 持久化：新实体入库
                try:
                    from yolov8.utils.database import db_manager

                    db_manager.insert_entity(obj_id, label, now)
                except ImportError:
                    pass
                logger.debug(f"Graph: New entity created - {label} ({obj_id})")

            self.entities[obj_id].add_footprint(center, camera_id)

            # ✅ 持久化：更新轨迹与最后目击时间
            try:
                from yolov8.utils.database import db_manager

                db_manager.insert_entity(obj_id, label, now)  # Update last_seen
                db_manager.insert_footprint(
                    obj_id, now, camera_id, center[0], center[1]
                )
            except ImportError:
                pass

        self._cleanup_expired_entities(now)

    def _cleanup_expired_entities(self, current_time: float):
        """清理已消失过久的实体"""
        expired = [
            eid
            for eid, node in self.entities.items()
            if current_time - node.last_seen > self.drift_threshold
        ]
        for eid in expired:
            # 可以在此处执行“历史归档”逻辑
            del self.entities[eid]

    def query_trajectory(self, entity_id: str) -> List[Dict[str, Any]]:
        """查询指定实体的全量时空轨迹"""
        node = self.entities.get(entity_id)
        return node.footprints if node else []

    def get_cross_camera_entities(self) -> List[str]:
        """识别出在多个摄像头下出现过的“高价值”实体"""
        results = []
        for eid, node in self.entities.items():
            cameras = {f["camera_id"] for f in node.footprints}
            if len(cameras) > 1:
                results.append(eid)
        return results


# 实例
knowledge_graph = KnowledgeGraph()
