"""Federated learning server orchestration."""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch

from yolov8.core.experimental.federated.federated_checkpoint_store import (
    FederatedCheckpointStore,
)
from yolov8.utils.common.env_config import get_config_manager
from yolov8.utils.common.filesystem_retry import (
    load_filesystem_retry_settings,
    retry_filesystem_access_error,
)


_CONFIG_PREFIX = "experimental.federated.server"
_SUPPORTED_METHODS = frozenset({"fedavg", "fedprox", "weighted"})
logger = logging.getLogger(__name__)


def _required_value(config: Any, name: str) -> Any:
    key = f"{_CONFIG_PREFIX}.{name}"
    value = config.get(key, None)
    if value is None:
        raise ValueError(f"缺少联邦服务端配置: {key}")
    return value


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} 必须是正整数")
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是正整数") from exc
    if number <= 0 or number != value:
        raise ValueError(f"{name} 必须是正整数")
    return number


def _positive_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} 必须是有限正数")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是有限正数") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} 必须是有限正数")
    return number


@dataclass(frozen=True)
class FederatedServerSettings:
    num_clients: int
    min_clients_per_round: int
    aggregation_method: str
    global_learning_rate: float
    default_quality_weight: float

    @classmethod
    def from_config(
        cls,
        config: Any,
        *,
        num_clients: int | None,
        aggregation_method: str | None,
        min_clients_per_round: int | None,
        global_learning_rate: float | None,
    ) -> "FederatedServerSettings":
        configured_clients = _required_value(config, "num_clients")
        configured_minimum = _required_value(config, "min_clients_per_round")
        configured_method = _required_value(config, "aggregation_method")
        configured_rate = _required_value(config, "global_learning_rate")
        quality_weight = _positive_float(
            _required_value(config, "default_quality_weight"),
            "default_quality_weight",
        )

        clients = _positive_int(
            configured_clients if num_clients is None else num_clients,
            "num_clients",
        )
        minimum = _positive_int(
            configured_minimum
            if min_clients_per_round is None
            else min_clients_per_round,
            "min_clients_per_round",
        )
        if minimum > clients:
            raise ValueError("min_clients_per_round 不能大于 num_clients")

        method = (
            str(configured_method if aggregation_method is None else aggregation_method)
            .strip()
            .lower()
        )
        if method not in _SUPPORTED_METHODS:
            raise ValueError(f"不支持的聚合方法: {method}")
        rate = _positive_float(
            configured_rate if global_learning_rate is None else global_learning_rate,
            "global_learning_rate",
        )
        return cls(clients, minimum, method, rate, quality_weight)


class FederatedServer:
    """Validate, aggregate, and atomically persist federated model updates."""

    def __init__(
        self,
        global_model_path: str,
        num_clients: int | None = None,
        aggregation_method: str | None = None,
        *,
        min_clients_per_round: int | None = None,
        global_learning_rate: float | None = None,
        config: Any = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        normalized_path = str(global_model_path or "").strip()
        if not normalized_path:
            raise ValueError("global_model_path 不能为空")

        self._config = config if config is not None else get_config_manager()
        self._settings = FederatedServerSettings.from_config(
            self._config,
            num_clients=num_clients,
            aggregation_method=aggregation_method,
            min_clients_per_round=min_clients_per_round,
            global_learning_rate=global_learning_rate,
        )
        self._filesystem_retry_settings = load_filesystem_retry_settings(
            self._config
        )
        self.global_model_path = Path(normalized_path)
        self.num_clients = self._settings.num_clients
        self.min_clients_per_round = self._settings.min_clients_per_round
        self.aggregation_method = self._settings.aggregation_method
        self.global_learning_rate = self._settings.global_learning_rate
        self._clock = clock if clock is not None else time.time
        self._lock = threading.RLock()
        self.current_round = 0
        self.client_updates: list[dict[str, Any]] = []
        self.training_history: list[dict[str, Any]] = []
        self._checkpoint_store = FederatedCheckpointStore(
            self.global_model_path,
            self._filesystem_retry_settings,
        )
        self.global_state_dict = self._checkpoint_store.load()

    def receive_client_update(
        self,
        client_id: int | str,
        update_package: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Validate and retain the latest update from one client."""
        client_key = self._normalize_client_id(client_id)
        if not isinstance(update_package, Mapping):
            raise TypeError("update_package 必须是映射")
        if "gradients" not in update_package or "num_samples" not in update_package:
            raise ValueError("update_package 缺少 gradients 或 num_samples")

        with self._lock:
            gradients = self._sanitize_gradients(update_package["gradients"])
            num_samples = _positive_int(update_package["num_samples"], "num_samples")
            quality_weight = _positive_float(
                update_package.get(
                    "quality_weight",
                    self._settings.default_quality_weight,
                ),
                "quality_weight",
            )
            epsilon = update_package.get("epsilon")
            if epsilon is not None:
                epsilon = _positive_float(epsilon, "epsilon")
            clip_norm = update_package.get("clip_norm")
            if clip_norm is not None:
                clip_norm = _positive_float(clip_norm, "clip_norm")
            fingerprint = update_package.get("fingerprint", "")
            if not isinstance(fingerprint, str):
                raise TypeError("fingerprint 必须是字符串")
            privacy_mechanism = update_package.get("privacy_mechanism", "")
            if not isinstance(privacy_mechanism, str):
                raise TypeError("privacy_mechanism 必须是字符串")
            base_round = update_package.get("base_round", self.current_round)
            if (
                isinstance(base_round, bool)
                or not isinstance(base_round, int)
                or base_round < 0
            ):
                raise ValueError("base_round 必须是非负整数")
            if base_round != self.current_round:
                raise ValueError(
                    f"客户端更新基于第 {base_round} 轮，"
                    f"服务端当前为第 {self.current_round} 轮"
                )

            record = {
                "client_id": client_id,
                "_client_key": client_key,
                "gradients": gradients,
                "num_samples": num_samples,
                "quality_weight": quality_weight,
                "fingerprint": fingerprint,
                "epsilon": epsilon,
                "clip_norm": clip_norm,
                "privacy_mechanism": privacy_mechanism,
                "base_round": base_round,
                "timestamp": float(self._clock()),
            }
            existing_index = next(
                (
                    index
                    for index, update in enumerate(self.client_updates)
                    if update["_client_key"] == client_key
                ),
                None,
            )
            if existing_index is None:
                if len(self.client_updates) >= self.num_clients:
                    raise ValueError(
                        f"客户端更新数量已达到配置上限: {self.num_clients}"
                    )
                self.client_updates.append(record)
            else:
                self.client_updates[existing_index] = record
        logger.info("收到客户端 %s 的更新（样本数: %s）", client_id, num_samples)
        return self._public_update(record)

    def aggregate_updates(self) -> dict[str, torch.Tensor]:
        """Aggregate all unique client updates using the configured method."""
        with self._lock:
            count = len(self.client_updates)
            if count < self.min_clients_per_round:
                raise ValueError(
                    f"有效客户端数量不足: {count}/{self.min_clients_per_round}"
                )
            if self.aggregation_method == "weighted":
                return self._weighted_aggregation()
            if self.aggregation_method in {"fedavg", "fedprox"}:
                return self._federated_averaging()
            raise ValueError(f"不支持的聚合方法: {self.aggregation_method}")

    def _federated_averaging(self) -> dict[str, torch.Tensor]:
        """Aggregate by sample count, as used by FedAvg and FedProx servers."""
        return self._aggregate_by_weight(lambda update: float(update["num_samples"]))

    def _weighted_aggregation(self) -> dict[str, torch.Tensor]:
        """Aggregate by sample count and the client's declared quality weight."""
        return self._aggregate_by_weight(
            lambda update: (
                float(update["num_samples"]) * float(update["quality_weight"])
            )
        )

    def _aggregate_by_weight(
        self,
        weight_for: Callable[[Mapping[str, Any]], float],
    ) -> dict[str, torch.Tensor]:
        all_keys = sorted(
            {key for update in self.client_updates for key in update["gradients"]}
        )
        aggregated: dict[str, torch.Tensor] = {}
        for key in all_keys:
            contributors = [
                (update, weight_for(update))
                for update in self.client_updates
                if key in update["gradients"]
            ]
            total_weight = sum(weight for _, weight in contributors)
            if not math.isfinite(total_weight) or total_weight <= 0:
                raise ValueError(f"参数 {key} 的聚合权重无效")
            target = self.global_state_dict[key]
            combined = torch.zeros_like(target)
            for update, weight in contributors:
                gradient = update["gradients"][key].to(
                    device=target.device,
                    dtype=target.dtype,
                )
                combined.add_(gradient, alpha=weight / total_weight)
            aggregated[key] = combined
        if not aggregated:
            raise ValueError("客户端更新未包含可聚合参数")
        logger.info(
            "%s 聚合完成，客户端数: %s",
            self.aggregation_method,
            len(self.client_updates),
        )
        return aggregated

    def update_global_model(
        self,
        global_gradients: Mapping[str, torch.Tensor],
        learning_rate: float | None = None,
        *,
        round_number: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Validate gradients, atomically persist a candidate, then publish it."""
        with self._lock:
            gradients = self._sanitize_gradients(global_gradients)
            rate = _positive_float(
                self.global_learning_rate if learning_rate is None else learning_rate,
                "learning_rate",
            )
            persisted_round = (
                self.current_round if round_number is None else round_number
            )
            if (
                isinstance(persisted_round, bool)
                or not isinstance(persisted_round, int)
                or persisted_round < 0
            ):
                raise ValueError("round_number 必须是非负整数")

            candidate = {
                key: value.detach().clone()
                for key, value in self.global_state_dict.items()
            }
            for key, gradient in gradients.items():
                target = candidate[key]
                candidate[key] = target + rate * gradient.to(
                    device=target.device,
                    dtype=target.dtype,
                )

            self._checkpoint_store.save(
                candidate,
                metadata={
                    "round": persisted_round,
                    "num_clients": len(self.client_updates),
                    "timestamp": float(self._clock()),
                },
            )
            self.global_state_dict = candidate
            logger.info("全局模型已原子保存到 %s", self.global_model_path)
            return self._clone_state(candidate)

    def run_training_round(
        self,
        learning_rate: float | None = None,
    ) -> dict[str, torch.Tensor]:
        """Complete one round; failed aggregation or persistence changes no round."""
        with self._lock:
            next_round = self.current_round + 1
            global_gradients = self.aggregate_updates()
            result = self.update_global_model(
                global_gradients,
                learning_rate,
                round_number=next_round,
            )
            completed_at = float(self._clock())
            self.current_round = next_round
            self.training_history.append(
                {
                    "round": next_round,
                    "num_clients": len(self.client_updates),
                    "timestamp": completed_at,
                }
            )
            self.client_updates.clear()
            logger.info("第 %s 轮联邦训练完成", next_round)
            return result

    def get_global_state(self) -> dict[str, torch.Tensor]:
        """Return tensor clones so callers cannot mutate server state."""
        with self._lock:
            return self._clone_state(self.global_state_dict)

    def save_training_history(self, output_path: str) -> None:
        """Atomically persist a UTF-8 JSON snapshot of the training history."""
        normalized_path = str(output_path or "").strip()
        if not normalized_path:
            raise ValueError("output_path 不能为空")
        destination = Path(normalized_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            history = [dict(item) for item in self.training_history]

        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="",
                prefix=f".{destination.name}.",
                suffix=".tmp",
                dir=destination.parent,
                delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
                json.dump(history, temporary, ensure_ascii=False, indent=2)
            retry_filesystem_access_error(
                lambda: os.replace(temporary_path, destination),
                self._filesystem_retry_settings,
            )
            temporary_path = None
        finally:
            if temporary_path is not None:
                try:
                    retry_filesystem_access_error(
                        lambda: temporary_path.unlink(missing_ok=True),
                        self._filesystem_retry_settings,
                    )
                except OSError:
                    logger.warning(
                        "Failed to remove federated history temporary file %s",
                        temporary_path,
                        exc_info=True,
                    )
        logger.info("训练历史已原子保存到 %s", destination)

    def get_summary(self) -> dict[str, Any]:
        """Return an isolated snapshot of server progress."""
        with self._lock:
            return {
                "total_rounds": self.current_round,
                "num_clients": self.num_clients,
                "min_clients_per_round": self.min_clients_per_round,
                "aggregation_method": self.aggregation_method,
                "global_model_path": str(self.global_model_path),
                "pending_clients": len(self.client_updates),
                "history": [dict(item) for item in self.training_history],
            }

    def _sanitize_gradients(self, gradients: Any) -> dict[str, torch.Tensor]:
        if not isinstance(gradients, Mapping) or not gradients:
            raise ValueError("gradients 必须是非空映射")
        sanitized: dict[str, torch.Tensor] = {}
        for key, gradient in gradients.items():
            if not isinstance(key, str) or not key:
                raise TypeError("梯度参数名称必须是非空字符串")
            if key not in self.global_state_dict:
                raise KeyError(f"更新包含未知模型参数: {key}")
            target = self.global_state_dict[key]
            if not isinstance(gradient, torch.Tensor):
                raise TypeError(f"参数 {key} 的梯度必须是张量")
            if target.shape != gradient.shape:
                raise ValueError(f"参数 {key} 的梯度形状不匹配")
            if not target.is_floating_point() or not gradient.is_floating_point():
                raise TypeError(f"参数 {key} 及其梯度必须是浮点张量")
            if not torch.isfinite(gradient).all():
                raise ValueError(f"参数 {key} 的梯度包含 NaN 或无穷值")
            sanitized[key] = gradient.detach().cpu().clone()
        return sanitized

    @staticmethod
    def _normalize_client_id(client_id: int | str) -> str:
        if isinstance(client_id, bool) or not isinstance(client_id, (int, str)):
            raise TypeError("client_id 必须是整数或字符串")
        if isinstance(client_id, int) and client_id < 0:
            raise ValueError("client_id 不能为负数")
        normalized = str(client_id).strip()
        if not normalized:
            raise ValueError("client_id 不能为空")
        return normalized

    @staticmethod
    def _clone_state(
        state: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        return {key: value.detach().clone() for key, value in state.items()}

    @staticmethod
    def _public_update(record: Mapping[str, Any]) -> dict[str, Any]:
        public = {
            key: value
            for key, value in record.items()
            if not key.startswith("_") and key != "gradients"
        }
        public["gradients"] = {
            key: value.detach().clone() for key, value in record["gradients"].items()
        }
        return public


__all__ = ["FederatedServer", "FederatedServerSettings"]
