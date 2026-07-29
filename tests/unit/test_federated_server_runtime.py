from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from yolov8.core.experimental.federated.federated_server import FederatedServer
from yolov8.utils.common.filesystem_retry import FilesystemRetrySettings
from yolov8.utils.security import safe_torch_load


class FakeConfig:
    def __init__(self, overrides=None):
        self.values = {
            "experimental.federated.server.num_clients": 3,
            "experimental.federated.server.min_clients_per_round": 1,
            "experimental.federated.server.aggregation_method": "fedavg",
            "experimental.federated.server.global_learning_rate": 0.25,
            "experimental.federated.server.default_quality_weight": 1.0,
        }
        self.values.update(overrides or {})

    def get(self, key, default=None):
        return self.values.get(key, default)


def make_checkpoint(path: Path) -> None:
    torch.save(
        {
            "model": {
                "weight": torch.zeros(2, dtype=torch.float32),
                "bias": torch.zeros(1, dtype=torch.float32),
            },
            "optimizer": {"step": 3},
        },
        path,
    )


def make_server(path: Path, **kwargs) -> FederatedServer:
    make_checkpoint(path)
    return FederatedServer(str(path), config=FakeConfig(), **kwargs)


def test_receive_validates_deduplicates_and_enforces_capacity(tmp_path):
    server = make_server(tmp_path / "global.pt", num_clients=2)
    valid = {
        "gradients": {"weight": torch.ones(2)},
        "num_samples": 10,
    }

    received = server.receive_client_update(1, valid)
    received["gradients"]["weight"].fill_(99)
    assert torch.equal(
        server.client_updates[0]["gradients"]["weight"],
        torch.ones(2),
    )
    replacement = {
        "gradients": {"weight": torch.full((2,), 2.0)},
        "num_samples": 20,
    }
    server.receive_client_update(1, replacement)
    assert len(server.client_updates) == 1
    assert server.client_updates[0]["num_samples"] == 20

    server.receive_client_update(2, valid)
    with pytest.raises(ValueError, match="配置上限"):
        server.receive_client_update(3, valid)
    with pytest.raises(ValueError, match="正整数"):
        server.receive_client_update(1, {**valid, "num_samples": 0})
    with pytest.raises(KeyError, match="未知模型参数"):
        server.receive_client_update(
            1,
            {"gradients": {"unknown": torch.ones(2)}, "num_samples": 1},
        )
    with pytest.raises(ValueError, match="形状不匹配"):
        server.receive_client_update(
            1,
            {"gradients": {"weight": torch.ones(3)}, "num_samples": 1},
        )
    with pytest.raises(ValueError, match="NaN"):
        server.receive_client_update(
            1,
            {
                "gradients": {"weight": torch.tensor([float("nan"), 0.0])},
                "num_samples": 1,
            },
        )
    with pytest.raises(TypeError, match="privacy_mechanism"):
        server.receive_client_update(
            1,
            {**valid, "privacy_mechanism": object()},
        )


def test_fedavg_normalizes_each_partial_parameter_independently(tmp_path):
    server = make_server(tmp_path / "global.pt")
    server.receive_client_update(
        "weight-client",
        {"gradients": {"weight": torch.ones(2)}, "num_samples": 1},
    )
    server.receive_client_update(
        "bias-client",
        {"gradients": {"bias": torch.full((1,), 2.0)}, "num_samples": 9},
    )

    aggregated = server.aggregate_updates()

    assert torch.equal(aggregated["weight"], torch.ones(2))
    assert torch.equal(aggregated["bias"], torch.full((1,), 2.0))


def test_round_requires_minimum_clients_and_rejects_stale_update(tmp_path):
    server = make_server(
        tmp_path / "global.pt",
        min_clients_per_round=2,
    )
    update = {
        "gradients": {"weight": torch.ones(2)},
        "num_samples": 1,
        "base_round": 0,
    }
    server.receive_client_update(1, update)
    with pytest.raises(ValueError, match="有效客户端数量不足"):
        server.run_training_round()
    assert server.current_round == 0
    assert len(server.client_updates) == 1

    server.receive_client_update(2, update)
    server.run_training_round()
    assert server.current_round == 1
    with pytest.raises(ValueError, match="服务端当前为第 1 轮"):
        server.receive_client_update(3, update)


def test_weighted_and_fedprox_aggregation_have_real_supported_semantics(tmp_path):
    weighted = make_server(
        tmp_path / "weighted.pt",
        aggregation_method="weighted",
    )
    weighted.receive_client_update(
        1,
        {
            "gradients": {"weight": torch.ones(2)},
            "num_samples": 10,
            "quality_weight": 1.0,
        },
    )
    weighted.receive_client_update(
        2,
        {
            "gradients": {"weight": torch.full((2,), 3.0)},
            "num_samples": 10,
            "quality_weight": 3.0,
        },
    )
    assert torch.allclose(
        weighted.aggregate_updates()["weight"],
        torch.full((2,), 2.5),
    )

    fedprox = make_server(
        tmp_path / "fedprox.pt",
        aggregation_method="fedprox",
    )
    fedprox.receive_client_update(
        1,
        {"gradients": {"weight": torch.ones(2)}, "num_samples": 1},
    )
    fedprox.receive_client_update(
        2,
        {"gradients": {"weight": torch.full((2,), 3.0)}, "num_samples": 3},
    )
    assert torch.allclose(
        fedprox.aggregate_updates()["weight"],
        torch.full((2,), 2.5),
    )


def test_failed_atomic_save_preserves_round_state_updates_and_file(tmp_path):
    model_path = tmp_path / "global.pt"
    server = make_server(model_path)
    server.receive_client_update(
        1,
        {"gradients": {"weight": torch.ones(2)}, "num_samples": 10},
    )
    before = server.get_global_state()

    with patch(
        "yolov8.core.experimental.federated.federated_checkpoint_store.torch.save",
        side_effect=OSError("disk full"),
    ):
        with pytest.raises(OSError, match="disk full"):
            server.run_training_round()

    assert server.current_round == 0
    assert len(server.client_updates) == 1
    assert torch.equal(server.get_global_state()["weight"], before["weight"])
    persisted = safe_torch_load(model_path, map_location="cpu")
    assert torch.equal(persisted["model"]["weight"], before["weight"])
    assert not list(tmp_path.glob(".global.pt.*.tmp"))

    result = server.run_training_round()
    assert server.current_round == 1
    assert not server.client_updates
    assert torch.allclose(result["weight"], torch.full((2,), 0.25))
    persisted = safe_torch_load(model_path, map_location="cpu")
    assert persisted["round"] == 1
    assert persisted["optimizer"] == {"step": 3}
    assert torch.equal(persisted["model"]["weight"], result["weight"])


def test_checkpoint_commit_retries_transient_sharing_conflict(tmp_path):
    model_path = tmp_path / "global.pt"
    server = make_server(model_path)
    server._checkpoint_store._retry_settings = FilesystemRetrySettings(2, 0)
    server.receive_client_update(
        1,
        {"gradients": {"weight": torch.ones(2)}, "num_samples": 1},
    )
    real_replace = os.replace
    attempts = 0

    def transient_replace(source, destination):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise PermissionError("simulated sharing conflict")
        return real_replace(source, destination)

    with patch(
        "yolov8.core.experimental.federated.federated_checkpoint_store.os.replace",
        side_effect=transient_replace,
    ):
        server.run_training_round()

    assert attempts == 2
    assert server.current_round == 1
    assert safe_torch_load(model_path, map_location="cpu")["round"] == 1


@pytest.mark.parametrize("wrapper_key", [None, "state_dict"])
def test_checkpoint_store_preserves_supported_state_layouts(tmp_path, wrapper_key):
    model_path = tmp_path / f"{wrapper_key or 'bare'}.pt"
    state = {"weight": torch.zeros(2), "bias": torch.zeros(1)}
    payload = state if wrapper_key is None else {wrapper_key: state, "tag": "kept"}
    torch.save(payload, model_path)
    server = FederatedServer(str(model_path), config=FakeConfig())
    server.update_global_model({"weight": torch.ones(2)})

    persisted = safe_torch_load(model_path, map_location="cpu")
    persisted_state = persisted if wrapper_key is None else persisted[wrapper_key]
    assert torch.allclose(persisted_state["weight"], torch.full((2,), 0.25))
    if wrapper_key is not None:
        assert persisted["tag"] == "kept"


def test_state_and_summary_are_isolated_and_history_save_is_atomic(tmp_path):
    server = make_server(tmp_path / "global.pt")
    exposed = server.get_global_state()
    exposed["weight"].fill_(99)
    assert torch.equal(server.get_global_state()["weight"], torch.zeros(2))

    server.receive_client_update(
        1,
        {"gradients": {"weight": torch.ones(2)}, "num_samples": 1},
    )
    server.run_training_round()
    summary = server.get_summary()
    summary["history"][0]["round"] = 99
    assert server.get_summary()["history"][0]["round"] == 1

    history_path = tmp_path / "nested" / "history.json"
    server.save_training_history(str(history_path))
    assert json.loads(history_path.read_text(encoding="utf-8"))[0]["round"] == 1
    assert not list(history_path.parent.glob(".history.json.*.tmp"))


def test_history_commit_retries_transient_sharing_conflict(tmp_path):
    server = make_server(tmp_path / "global.pt")
    server._filesystem_retry_settings = FilesystemRetrySettings(2, 0)
    server.training_history = [{"round": 1}]
    history_path = tmp_path / "history.json"
    real_replace = os.replace
    attempts = 0

    def transient_replace(source, destination):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise PermissionError("simulated sharing conflict")
        return real_replace(source, destination)

    with patch(
        "yolov8.core.experimental.federated.federated_server.os.replace",
        side_effect=transient_replace,
    ):
        server.save_training_history(str(history_path))

    assert attempts == 2
    assert json.loads(history_path.read_text(encoding="utf-8")) == [{"round": 1}]


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"experimental.federated.server.num_clients": 0}, "num_clients"),
        (
            {"experimental.federated.server.min_clients_per_round": 4},
            "不能大于",
        ),
        (
            {"experimental.federated.server.aggregation_method": "unknown"},
            "不支持",
        ),
        (
            {"experimental.federated.server.global_learning_rate": 0},
            "global_learning_rate",
        ),
    ],
)
def test_server_rejects_invalid_configuration(tmp_path, override, message):
    model_path = tmp_path / "global.pt"
    make_checkpoint(model_path)
    with pytest.raises(ValueError, match=message):
        FederatedServer(
            str(model_path),
            config=FakeConfig(override),
        )
