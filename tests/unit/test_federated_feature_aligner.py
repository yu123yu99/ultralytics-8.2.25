from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from yolov8.core.experimental.federated.federated_aligner import (
    FederatedFeatureAligner,
)


class DictConfig:
    def __init__(self, values: dict[str, object] | None = None) -> None:
        defaults = {
            "experimental.federated.aligner.max_spatial_distance": 0.5,
            "experimental.federated.aligner.min_cosine_similarity": 0.7,
            "experimental.federated.aligner.spatial_weight": 0.4,
            "experimental.federated.aligner.feature_weight": 0.6,
        }
        defaults.update(values or {})
        self.values = defaults

    def get(self, key: str, default=None):
        return self.values.get(key, default)


class FakeBus:
    def __init__(self) -> None:
        self.subscriptions: dict[str, list] = {}
        self.published: list[tuple[str, dict, str]] = []

    def subscribe(self, topic, callback) -> None:
        self.subscriptions.setdefault(topic, []).append(callback)

    def unsubscribe(self, topic, callback) -> None:
        self.subscriptions.get(topic, []).remove(callback)

    def publish(self, topic, payload, sender="system") -> None:
        self.published.append((topic, payload, sender))


def test_broadcast_updates_entities_and_summarizes_last_spatial_axes():
    bus = FakeBus()
    aligner = FederatedFeatureAligner(
        "node-a",
        config=DictConfig(),
        bus=bus,
        clock=lambda: 123.5,
    )
    features = np.arange(16, dtype=np.float32).reshape(2, 2, 2, 2)
    entities = [{"id": "local-1", "label": "person", "position": [0.0, 0.0]}]

    payload = aligner.broadcast_local_features(features, entities)

    assert payload["summary"] == [[1.5, 5.5], [9.5, 13.5]]
    assert payload["timestamp"] == 123.5
    assert list(aligner.local_entities) == ["local-1"]
    assert bus.published == [
        ("FEDERATED_SYNC_OUT", payload, "FederatedFeatureAligner"),
    ]


def test_remote_sync_selects_best_entity_and_emits_computed_confidence():
    bus = FakeBus()
    aligner = FederatedFeatureAligner(
        "node-a",
        config=DictConfig(),
        bus=bus,
        clock=lambda: 200.0,
    )
    aligner.update_local_entities(
        [
            {
                "id": "local-near",
                "label": "person",
                "position": [0.0, 0.0],
                "embedding": [1.0, 0.0],
            },
            {
                "id": "local-far",
                "label": "person",
                "position": [0.45, 0.0],
                "embedding": [0.8, 0.2],
            },
        ]
    )

    fused = aligner.handle_remote_sync(
        {
            "node_id": "node-b",
            "entities": [
                {
                    "id": "remote-1",
                    "label": "person",
                    "position": [0.05, 0.0],
                    "embedding": [0.99, 0.01],
                }
            ],
        }
    )

    assert len(fused) == 1
    assert fused[0]["master_id"] == "local-near"
    assert fused[0]["secondary_id"] == "remote-1"
    assert 0.9 < fused[0]["confidence"] < 1.0
    assert fused[0]["position_distance"] == pytest.approx(0.05)
    assert fused[0]["feature_similarity"] == pytest.approx(0.99994899)
    assert bus.published[-1] == (
        "ENTITY_FUSION",
        fused[0],
        "FederatedFeatureAligner",
    )
    assert aligner.get_federated_status() == {
        "connected_nodes": ["node-b"],
        "last_sync": 200.0,
        "local_entity_count": 2,
        "remote_entity_count": 1,
        "closed": False,
    }


def test_remote_sync_rejects_label_distance_and_feature_mismatches():
    bus = FakeBus()
    aligner = FederatedFeatureAligner(
        "node-a",
        config=DictConfig(),
        bus=bus,
    )
    aligner.update_local_entities(
        [
            {
                "id": "local-1",
                "label": "person",
                "position": [0.0, 0.0],
                "embedding": [1.0, 0.0],
            }
        ]
    )

    remote_entities = [
        {
            "id": "wrong-label",
            "label": "vehicle",
            "position": [0.0, 0.0],
            "embedding": [1.0, 0.0],
        },
        {
            "id": "too-far",
            "label": "person",
            "position": [2.0, 0.0],
            "embedding": [1.0, 0.0],
        },
        {
            "id": "wrong-feature",
            "label": "person",
            "position": [0.0, 0.0],
            "embedding": [-1.0, 0.0],
        },
    ]

    assert (
        aligner.handle_remote_sync(
            {"node_id": "node-b", "entities": remote_entities},
        )
        == []
    )
    assert not any(topic == "ENTITY_FUSION" for topic, _payload, _sender in bus.published)


def test_event_subscription_close_and_validation_contracts():
    bus = FakeBus()
    aligner = FederatedFeatureAligner(
        "node-a",
        config=DictConfig(),
        bus=bus,
    )
    callback = bus.subscriptions["FEDERATED_SYNC_IN"][0]
    callback(
        SimpleNamespace(
            payload={"node_id": "node-b", "entities": []},
        )
    )

    assert aligner.get_federated_status()["connected_nodes"] == ["node-b"]
    with pytest.raises(ValueError, match="id"):
        aligner.update_local_entities([{"label": "person"}])
    with pytest.raises(ValueError, match="至少需要两个"):
        aligner.broadcast_local_features(np.asarray([1.0]), [])

    aligner.close()
    aligner.close()
    assert bus.subscriptions["FEDERATED_SYNC_IN"] == []
    assert aligner.get_federated_status()["closed"] is True


def test_aligner_rejects_invalid_config():
    with pytest.raises(ValueError, match="max_spatial_distance"):
        FederatedFeatureAligner(
            "node-a",
            config=DictConfig(
                {
                    "experimental.federated.aligner.max_spatial_distance": 0,
                }
            ),
            bus=FakeBus(),
        )
