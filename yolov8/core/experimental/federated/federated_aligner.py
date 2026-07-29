#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""跨节点特征同步与实体对齐。"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from yolov8.utils.common.env_config import get_config_manager
from yolov8.utils.common.event_bus import EventBus, SystemEvent, event_bus


_CONFIG_PREFIX = "experimental.federated.aligner"
_SYNC_IN_TOPIC = "FEDERATED_SYNC_IN"
_SYNC_OUT_TOPIC = "FEDERATED_SYNC_OUT"
_FUSION_TOPIC = "ENTITY_FUSION"


def _required_float(config: Any, name: str) -> float:
    key = f"{_CONFIG_PREFIX}.{name}"
    value = config.get(key, None)
    if value is None:
        raise ValueError(f"缺少联邦实体对齐配置: {key}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} 必须是有限数值") from exc
    if not np.isfinite(number):
        raise ValueError(f"{key} 必须是有限数值")
    return number


@dataclass(frozen=True)
class AlignerSettings:
    """联邦实体匹配参数。"""

    max_spatial_distance: float
    min_cosine_similarity: float
    spatial_weight: float
    feature_weight: float

    @classmethod
    def from_config(cls, config: Any) -> "AlignerSettings":
        settings = cls(
            max_spatial_distance=_required_float(config, "max_spatial_distance"),
            min_cosine_similarity=_required_float(
                config,
                "min_cosine_similarity",
            ),
            spatial_weight=_required_float(config, "spatial_weight"),
            feature_weight=_required_float(config, "feature_weight"),
        )
        if settings.max_spatial_distance <= 0:
            raise ValueError("max_spatial_distance 必须大于 0")
        if not -1 <= settings.min_cosine_similarity <= 1:
            raise ValueError("min_cosine_similarity 必须位于 [-1, 1]")
        if settings.spatial_weight < 0 or settings.feature_weight < 0:
            raise ValueError("实体匹配权重不能为负数")
        if settings.spatial_weight + settings.feature_weight <= 0:
            raise ValueError("至少一个实体匹配权重必须大于 0")
        return settings


def _entity_id(entity: Mapping[str, Any]) -> str:
    entity_id = str(entity.get("id") or "").strip()
    if not entity_id:
        raise ValueError("联邦实体缺少非空 id")
    return entity_id


def _entity_label(entity: Mapping[str, Any]) -> str:
    for key in ("label", "class_name", "class_id", "cls"):
        value = entity.get(key)
        if value is not None and str(value).strip():
            return str(value).strip().casefold()
    return ""


def _finite_vector(value: Any) -> np.ndarray | None:
    if value is None or isinstance(value, (str, bytes)):
        return None
    try:
        vector = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if vector.size == 0 or not np.all(np.isfinite(vector)):
        return None
    return vector


def _spatial_vector(entity: Mapping[str, Any]) -> np.ndarray | None:
    for key in ("position", "spatial_vector", "center"):
        vector = _finite_vector(entity.get(key))
        if vector is not None:
            return vector

    bbox = _finite_vector(entity.get("bbox"))
    if bbox is None or bbox.size != 4:
        return None
    x1, y1, x2, y2 = bbox
    return np.asarray(((x1 + x2) / 2.0, (y1 + y2) / 2.0))


def _feature_vector(entity: Mapping[str, Any]) -> np.ndarray | None:
    for key in ("embedding", "feature", "features", "feature_vector"):
        vector = _finite_vector(entity.get(key))
        if vector is not None:
            return vector
    return None


def _cosine_similarity(left: np.ndarray, right: np.ndarray) -> float | None:
    if left.shape != right.shape:
        return None
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator <= np.finfo(np.float64).eps:
        return None
    similarity = float(np.dot(left, right) / denominator)
    return float(np.clip(similarity, -1.0, 1.0))


class FederatedFeatureAligner:
    """配置驱动的分布式实体对齐引擎。"""

    def __init__(
        self,
        node_id: str,
        *,
        config: Any = None,
        bus: EventBus | Any = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        normalized_node_id = str(node_id or "").strip()
        if not normalized_node_id:
            raise ValueError("node_id 不能为空")

        self.node_id = normalized_node_id
        self._config = config if config is not None else get_config_manager()
        self._settings = AlignerSettings.from_config(self._config)
        self._bus = bus if bus is not None else event_bus
        self._clock = clock if clock is not None else time.time
        self._lock = threading.RLock()
        self._closed = False
        self._last_sync = 0.0
        self.remote_features: dict[str, dict[str, Any]] = {}
        self.local_entities: dict[str, dict[str, Any]] = {}
        self._bus.subscribe(_SYNC_IN_TOPIC, self._on_sync_event)

    def update_local_entities(
        self,
        entities: Sequence[Mapping[str, Any]],
    ) -> None:
        """原子替换当前节点用于跨节点匹配的实体快照。"""
        if isinstance(entities, (str, bytes)) or not isinstance(entities, Sequence):
            raise TypeError("entities 必须是实体映射序列")
        normalized: dict[str, dict[str, Any]] = {}
        for entity in entities:
            if not isinstance(entity, Mapping):
                raise TypeError("每个联邦实体都必须是映射")
            copied = dict(entity)
            normalized[_entity_id(copied)] = copied
        with self._lock:
            self.local_entities = normalized

    def broadcast_local_features(
        self,
        features: np.ndarray,
        entities: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """更新本地实体，并广播空间维压缩后的特征摘要。"""
        feature_array = np.asarray(features)
        if feature_array.ndim < 2 or feature_array.size == 0:
            raise ValueError("features 至少需要两个非空维度")
        if not np.issubdtype(feature_array.dtype, np.number):
            raise TypeError("features 必须是数值数组")
        if not np.all(np.isfinite(feature_array)):
            raise ValueError("features 不能包含 NaN 或无穷值")

        self.update_local_entities(entities)
        spatial_axes = tuple(range(feature_array.ndim - 2, feature_array.ndim))
        payload = {
            "node_id": self.node_id,
            "summary": np.mean(feature_array, axis=spatial_axes).tolist(),
            "entities": [dict(entity) for entity in entities],
            "timestamp": float(self._clock()),
        }
        self._bus.publish(
            _SYNC_OUT_TOPIC,
            payload,
            sender="FederatedFeatureAligner",
        )
        return payload

    def _on_sync_event(self, event: SystemEvent) -> None:
        self.handle_remote_sync(event.payload)

    def handle_remote_sync(self, payload: Mapping[str, Any]) -> list[dict[str, Any]]:
        """保存远端快照并发布所有通过阈值的实体融合事件。"""
        if not isinstance(payload, Mapping):
            raise TypeError("联邦同步载荷必须是映射")
        remote_node = str(payload.get("node_id") or "").strip()
        if not remote_node:
            raise ValueError("联邦同步载荷缺少 node_id")
        if remote_node == self.node_id:
            return []

        remote_entities = payload.get("entities")
        if (
            isinstance(remote_entities, (str, bytes))
            or not isinstance(remote_entities, Sequence)
        ):
            raise TypeError("联邦同步载荷的 entities 必须是序列")
        normalized_entities: list[dict[str, Any]] = []
        for entity in remote_entities:
            if not isinstance(entity, Mapping):
                raise TypeError("远端实体必须是映射")
            copied = dict(entity)
            _entity_id(copied)
            normalized_entities.append(copied)

        received_at = float(self._clock())
        stored_payload = dict(payload)
        stored_payload["entities"] = normalized_entities
        stored_payload.setdefault("timestamp", received_at)
        with self._lock:
            self.remote_features[remote_node] = stored_payload
            self._last_sync = received_at
        return self._align_entities(remote_node, normalized_entities)

    def _align_entities(
        self,
        remote_node: str,
        remote_entities: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        fused: list[dict[str, Any]] = []
        for remote_entity in remote_entities:
            match = self._find_best_match(remote_entity)
            if match is None:
                continue

            remote_id = _entity_id(remote_entity)
            master_id = str(match["id"])
            if master_id == remote_id:
                continue
            fusion = {
                "master_id": master_id,
                "secondary_id": remote_id,
                "confidence": match["match_confidence"],
                "local_node_id": self.node_id,
                "remote_node_id": remote_node,
                "position_distance": match.get("position_distance"),
                "feature_similarity": match.get("feature_similarity"),
            }
            self._bus.publish(
                _FUSION_TOPIC,
                fusion,
                sender="FederatedFeatureAligner",
            )
            fused.append(fusion)
        return fused

    def _find_best_match(
        self,
        remote_entity: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        """按标签、空间距离和余弦相似度选择最高分本地实体。"""
        if not isinstance(remote_entity, Mapping):
            raise TypeError("remote_entity 必须是映射")
        _entity_id(remote_entity)
        remote_label = _entity_label(remote_entity)
        remote_position = _spatial_vector(remote_entity)
        remote_feature = _feature_vector(remote_entity)
        with self._lock:
            local_entities = tuple(self.local_entities.values())

        best_match: dict[str, Any] | None = None
        best_score = -1.0
        settings = self._settings
        for local_entity in local_entities:
            local_label = _entity_label(local_entity)
            if remote_label and local_label and remote_label != local_label:
                continue

            score_parts: list[tuple[float, float]] = []
            position_distance: float | None = None
            local_position = _spatial_vector(local_entity)
            if remote_position is not None and local_position is not None:
                if remote_position.shape != local_position.shape:
                    continue
                position_distance = float(
                    np.linalg.norm(remote_position - local_position),
                )
                if position_distance > settings.max_spatial_distance:
                    continue
                spatial_score = 1.0 / (
                    1.0 + position_distance / settings.max_spatial_distance
                )
                score_parts.append((spatial_score, settings.spatial_weight))

            feature_similarity: float | None = None
            local_feature = _feature_vector(local_entity)
            if remote_feature is not None and local_feature is not None:
                feature_similarity = _cosine_similarity(
                    remote_feature,
                    local_feature,
                )
                if (
                    feature_similarity is None
                    or feature_similarity < settings.min_cosine_similarity
                ):
                    continue
                feature_score = (feature_similarity + 1.0) / 2.0
                score_parts.append((feature_score, settings.feature_weight))

            active_weight = sum(weight for _score, weight in score_parts if weight > 0)
            if not score_parts or active_weight <= 0:
                continue
            score = sum(
                component_score * weight
                for component_score, weight in score_parts
                if weight > 0
            ) / active_weight
            if score <= best_score:
                continue

            best_score = score
            best_match = dict(local_entity)
            best_match["match_confidence"] = round(float(score), 6)
            best_match["position_distance"] = position_distance
            best_match["feature_similarity"] = feature_similarity
        return best_match

    def get_federated_status(self) -> dict[str, Any]:
        """返回当前节点的可观测联邦同步状态。"""
        with self._lock:
            return {
                "connected_nodes": sorted(self.remote_features),
                "last_sync": self._last_sync,
                "local_entity_count": len(self.local_entities),
                "remote_entity_count": sum(
                    len(snapshot.get("entities", ()))
                    for snapshot in self.remote_features.values()
                ),
                "closed": self._closed,
            }

    def close(self) -> None:
        """退订入站事件，使实例可被及时回收。"""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._bus.unsubscribe(_SYNC_IN_TOPIC, self._on_sync_event)


__all__ = ["AlignerSettings", "FederatedFeatureAligner"]
