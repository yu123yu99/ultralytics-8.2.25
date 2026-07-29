#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""联邦数值更新聚合与隐私扰动。"""

from __future__ import annotations

import hashlib
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from typing import Any

import numpy as np
import torch

from yolov8.utils.common.env_config import get_config_manager
from yolov8.utils.common.event_bus import EventBus, event_bus


_CONFIG_PREFIX = "experimental.federated.aggregator"
_WEIGHTS_TOPIC = "FEDERATED_WEIGHTS_UPDATE"
_UI_TOPIC = "FEDERATED_UI_SYNC"


def _required_number(config: Any, name: str, cast):
    key = f"{_CONFIG_PREFIX}.{name}"
    value = config.get(key, None)
    if value is None:
        raise ValueError(f"缺少联邦聚合配置: {key}")
    try:
        number = cast(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} 配置值无效") from exc
    if isinstance(number, float) and not np.isfinite(number):
        raise ValueError(f"{key} 必须是有限数值")
    return number


@dataclass(frozen=True)
class AggregatorSettings:
    """联邦聚合及本地差分隐私参数。"""

    min_nodes: int
    privacy_epsilon: float
    clip_norm: float

    @classmethod
    def from_config(cls, config: Any) -> "AggregatorSettings":
        settings = cls(
            min_nodes=_required_number(config, "min_nodes", int),
            privacy_epsilon=_required_number(
                config,
                "privacy_epsilon",
                float,
            ),
            clip_norm=_required_number(config, "clip_norm", float),
        )
        if settings.min_nodes <= 0:
            raise ValueError("min_nodes 必须是正整数")
        if settings.privacy_epsilon <= 0:
            raise ValueError("privacy_epsilon 必须大于 0")
        if settings.clip_norm <= 0:
            raise ValueError("clip_norm 必须大于 0")
        return settings


def _average_values(values: list[Any], path: str = "update") -> Any:
    first = values[0]
    if isinstance(first, torch.Tensor):
        if not all(
            isinstance(value, torch.Tensor)
            and value.shape == first.shape
            and value.device == first.device
            for value in values
        ):
            raise ValueError(f"{path} 的张量形状或设备不一致")
        return torch.stack(values).mean(dim=0)

    if isinstance(first, np.ndarray):
        if not all(
            isinstance(value, np.ndarray) and value.shape == first.shape
            for value in values
        ):
            raise ValueError(f"{path} 的数组形状不一致")
        return np.stack(values).mean(axis=0)

    if isinstance(first, Real) and not isinstance(first, bool):
        if not all(isinstance(value, Real) and not isinstance(value, bool) for value in values):
            raise TypeError(f"{path} 的数值类型不一致")
        return float(np.mean(values))

    if isinstance(first, Mapping):
        expected_keys = set(first)
        if not all(isinstance(value, Mapping) and set(value) == expected_keys for value in values):
            raise ValueError(f"{path} 的更新键不一致")
        return {
            key: _average_values(
                [value[key] for value in values],
                f"{path}.{key}",
            )
            for key in sorted(expected_keys)
        }

    raise TypeError(f"{path} 只能包含数值、数组、张量或嵌套映射")


def _update_digest(hasher: Any, value: Any) -> None:
    if isinstance(value, Mapping):
        for key in sorted(value):
            hasher.update(str(key).encode("utf-8"))
            _update_digest(hasher, value[key])
        return
    if isinstance(value, torch.Tensor):
        array = value.detach().cpu().contiguous().numpy()
    elif isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
    else:
        array = np.asarray(value, dtype=np.float64)
    hasher.update(str(array.dtype).encode("ascii"))
    hasher.update(str(array.shape).encode("ascii"))
    hasher.update(array.tobytes())


class FederatedAggregator:
    """对唯一节点更新执行隐私扰动、联邦平均和事件发布。"""

    def __init__(
        self,
        *,
        config: Any = None,
        bus: EventBus | Any = None,
        rng: Any = None,
        clock=None,
    ) -> None:
        self._config = config if config is not None else get_config_manager()
        self._settings = AggregatorSettings.from_config(self._config)
        self._bus = bus if bus is not None else event_bus
        self._rng = rng if rng is not None else np.random.default_rng()
        self._clock = clock if clock is not None else time.time
        self._lock = threading.RLock()
        self.node_updates: list[dict[str, Any]] = []
        self.global_knowledge_fingerprint = ""
        self.privacy_budget = self._settings.privacy_epsilon
        self._known_nodes: set[str] = set()
        self._evolution_cycles = 0
        self._last_version = ""

    def receive_update(
        self,
        node_id: str,
        local_update: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        """接收节点最新更新，并在达到唯一节点阈值时执行聚合。"""
        normalized_node_id = str(node_id or "").strip()
        if not normalized_node_id:
            raise ValueError("node_id 不能为空")
        if not isinstance(local_update, Mapping) or not local_update:
            raise ValueError("local_update 必须是非空数值映射")

        sanitized_update = self._apply_differential_privacy(local_update)
        record = {
            "node": normalized_node_id,
            "data": sanitized_update,
            "ts": float(self._clock()),
        }
        with self._lock:
            self._known_nodes.add(normalized_node_id)
            self.node_updates = [
                existing
                for existing in self.node_updates
                if existing["node"] != normalized_node_id
            ]
            self.node_updates.append(record)
            ready = len(self.node_updates) >= self._settings.min_nodes
        return self._aggregate_and_broadcast() if ready else None

    def _noise(self, shape) -> np.ndarray:
        scale = self._settings.clip_norm / self._settings.privacy_epsilon
        return np.asarray(
            self._rng.laplace(0.0, scale, size=shape),
            dtype=np.float64,
        )

    def _apply_differential_privacy(
        self,
        data: Mapping[str, Any],
    ) -> dict[str, Any]:
        """递归裁剪数值叶子并注入拉普拉斯噪声。"""

        def sanitize(value: Any, path: str) -> Any:
            if isinstance(value, Mapping):
                if not value:
                    raise ValueError(f"{path} 不能为空映射")
                return {
                    key: sanitize(item, f"{path}.{key}")
                    for key, item in value.items()
                }

            if isinstance(value, torch.Tensor):
                if not value.is_floating_point():
                    raise TypeError(f"{path} 必须是浮点张量")
                sanitized = value.detach().clone()
                norm = float(torch.linalg.vector_norm(sanitized).item())
                if not np.isfinite(norm):
                    raise ValueError(f"{path} 不能包含 NaN 或无穷值")
                if norm > self._settings.clip_norm:
                    sanitized.mul_(self._settings.clip_norm / norm)
                noise = torch.as_tensor(
                    self._noise(tuple(sanitized.shape)),
                    dtype=sanitized.dtype,
                    device=sanitized.device,
                )
                return sanitized + noise

            if isinstance(value, np.ndarray):
                if not np.issubdtype(value.dtype, np.floating):
                    raise TypeError(f"{path} 必须是浮点数组")
                sanitized = np.asarray(value).copy()
                norm = float(np.linalg.norm(sanitized))
                if not np.isfinite(norm):
                    raise ValueError(f"{path} 不能包含 NaN 或无穷值")
                if norm > self._settings.clip_norm:
                    sanitized *= self._settings.clip_norm / norm
                return sanitized + self._noise(sanitized.shape).astype(
                    sanitized.dtype,
                    copy=False,
                )

            if isinstance(value, Real) and not isinstance(value, bool):
                number = float(value)
                if not np.isfinite(number):
                    raise ValueError(f"{path} 必须是有限数值")
                clipped = float(
                    np.clip(
                        number,
                        -self._settings.clip_norm,
                        self._settings.clip_norm,
                    )
                )
                return clipped + float(self._noise(()))

            raise TypeError(f"{path} 只能包含浮点数值、数组、张量或嵌套映射")

        return {
            key: sanitize(value, f"update.{key}")
            for key, value in data.items()
        }

    def _aggregate_and_broadcast(self) -> dict[str, Any]:
        """执行联邦平均，发布真实更新与可观测状态，并清空本轮缓存。"""
        with self._lock:
            if len(self.node_updates) < self._settings.min_nodes:
                raise RuntimeError("尚未达到联邦聚合最小节点数")
            records = list(self.node_updates)
            aggregated = _average_values(
                [record["data"] for record in records],
            )
            hasher = hashlib.sha256()
            _update_digest(hasher, aggregated)
            fingerprint = hasher.hexdigest()
            self._evolution_cycles += 1
            version = (
                f"FED_v{self._evolution_cycles:06d}_{fingerprint[:8]}"
            )
            self.global_knowledge_fingerprint = fingerprint
            self._last_version = version
            self.node_updates = []

        weights_payload = {
            "version": version,
            "nodes_contributed": len(records),
            "node_ids": sorted(record["node"] for record in records),
            "fingerprint": fingerprint,
            "update": aggregated,
        }
        self._bus.publish(
            _WEIGHTS_TOPIC,
            weights_payload,
            sender="FederatedAggregator",
        )
        self._bus.publish(
            _UI_TOPIC,
            {
                "global_version": version,
                "contribution_nodes": len(records),
                "fingerprint": fingerprint,
            },
            sender="FederatedAggregator",
        )
        return weights_payload

    def get_federated_status(self) -> dict[str, Any]:
        """返回真实的联邦聚合状态。"""
        with self._lock:
            return {
                "privacy_enabled": True,
                "privacy_epsilon": self._settings.privacy_epsilon,
                "clip_norm": self._settings.clip_norm,
                "known_nodes": sorted(self._known_nodes),
                "pending_nodes": sorted(
                    record["node"] for record in self.node_updates
                ),
                "min_nodes": self._settings.min_nodes,
                "evolution_cycles": self._evolution_cycles,
                "last_version": self._last_version,
                "global_knowledge_fingerprint": self.global_knowledge_fingerprint,
            }


federated_aggregator = FederatedAggregator()


__all__ = [
    "AggregatorSettings",
    "FederatedAggregator",
    "federated_aggregator",
]
