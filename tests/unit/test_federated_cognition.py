from __future__ import annotations

import numpy as np
import pytest
import torch

from yolov8.core.experimental.federated.federated_cognition import (
    FederatedAggregator,
)


class DictConfig:
    def __init__(self, values: dict[str, object] | None = None) -> None:
        defaults = {
            "experimental.federated.aggregator.min_nodes": 2,
            "experimental.federated.aggregator.privacy_epsilon": 2.0,
            "experimental.federated.aggregator.clip_norm": 1.0,
        }
        defaults.update(values or {})
        self.values = defaults

    def get(self, key: str, default=None):
        return self.values.get(key, default)


class ZeroNoiseRng:
    def laplace(self, _location, _scale, size):
        return np.zeros(size)


class FakeBus:
    def __init__(self) -> None:
        self.published: list[tuple[str, dict, str]] = []

    def publish(self, topic, payload, sender="system") -> None:
        self.published.append((topic, payload, sender))


def test_aggregator_deduplicates_nodes_and_publishes_real_average():
    bus = FakeBus()
    aggregator = FederatedAggregator(
        config=DictConfig(),
        bus=bus,
        rng=ZeroNoiseRng(),
        clock=lambda: 10.0,
    )

    assert (
        aggregator.receive_update(
            "node-a",
            {"weight": torch.tensor([2.0, 0.0]), "bias": 2.0},
        )
        is None
    )
    assert (
        aggregator.receive_update(
            "node-a",
            {"weight": torch.tensor([1.0, 0.0]), "bias": 1.0},
        )
        is None
    )
    result = aggregator.receive_update(
        "node-b",
        {"weight": torch.tensor([0.0, 2.0]), "bias": -2.0},
    )

    assert result is not None
    assert result["nodes_contributed"] == 2
    assert result["node_ids"] == ["node-a", "node-b"]
    assert torch.allclose(
        result["update"]["weight"],
        torch.tensor([0.5, 0.5]),
    )
    assert result["update"]["bias"] == pytest.approx(0.0)
    assert len(result["fingerprint"]) == 64
    assert result["version"].startswith("FED_v000001_")
    assert bus.published[0] == (
        "FEDERATED_WEIGHTS_UPDATE",
        result,
        "FederatedAggregator",
    )
    assert bus.published[1][0] == "FEDERATED_UI_SYNC"


def test_privacy_sanitizer_clips_without_mutating_inputs():
    aggregator = FederatedAggregator(
        config=DictConfig(),
        bus=FakeBus(),
        rng=ZeroNoiseRng(),
    )
    tensor = torch.tensor([3.0, 4.0])
    array = np.asarray([0.0, 2.0], dtype=np.float32)

    sanitized = aggregator._apply_differential_privacy(
        {"tensor": tensor, "nested": {"array": array, "scalar": 5.0}},
    )

    assert torch.allclose(sanitized["tensor"], torch.tensor([0.6, 0.8]))
    assert np.allclose(sanitized["nested"]["array"], np.asarray([0.0, 1.0]))
    assert sanitized["nested"]["scalar"] == 1.0
    assert torch.equal(tensor, torch.tensor([3.0, 4.0]))
    assert np.array_equal(array, np.asarray([0.0, 2.0]))


def test_aggregator_status_reports_observed_state_instead_of_fake_counts():
    aggregator = FederatedAggregator(
        config=DictConfig(
            {"experimental.federated.aggregator.min_nodes": 3},
        ),
        bus=FakeBus(),
        rng=ZeroNoiseRng(),
    )
    aggregator.receive_update("node-b", {"weight": np.asarray([0.2])})
    aggregator.receive_update("node-a", {"weight": np.asarray([0.3])})

    assert aggregator.get_federated_status() == {
        "privacy_enabled": True,
        "privacy_epsilon": 2.0,
        "clip_norm": 1.0,
        "known_nodes": ["node-a", "node-b"],
        "pending_nodes": ["node-a", "node-b"],
        "min_nodes": 3,
        "evolution_cycles": 0,
        "last_version": "",
        "global_knowledge_fingerprint": "",
    }


def test_aggregator_rejects_invalid_updates_and_shapes():
    aggregator = FederatedAggregator(
        config=DictConfig(),
        bus=FakeBus(),
        rng=ZeroNoiseRng(),
    )

    with pytest.raises(ValueError, match="node_id"):
        aggregator.receive_update("", {"weight": 1.0})
    with pytest.raises(ValueError, match="非空"):
        aggregator.receive_update("node-a", {})
    with pytest.raises(TypeError, match="浮点张量"):
        aggregator.receive_update(
            "node-a",
            {"weight": torch.tensor([1], dtype=torch.int64)},
        )

    aggregator.receive_update("node-a", {"weight": np.asarray([1.0])})
    with pytest.raises(ValueError, match="形状"):
        aggregator.receive_update(
            "node-b",
            {"weight": np.asarray([1.0, 2.0])},
        )


def test_aggregator_rejects_invalid_privacy_config():
    with pytest.raises(ValueError, match="privacy_epsilon"):
        FederatedAggregator(
            config=DictConfig(
                {
                    "experimental.federated.aggregator.privacy_epsilon": 0,
                }
            ),
            bus=FakeBus(),
        )
