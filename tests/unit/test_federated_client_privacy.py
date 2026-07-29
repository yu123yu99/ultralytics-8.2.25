from __future__ import annotations

import hashlib
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from yolov8.core.experimental.federated.federated_client import FederatedClient
from yolov8.utils.common.filesystem_retry import FilesystemRetrySettings


class DictConfig:
    def __init__(self, values: dict[str, object] | None = None) -> None:
        defaults = {
            "experimental.federated.client.privacy_epsilon": 2.0,
            "experimental.federated.client.l1_clip_norm": 1.0,
            "experimental.federated.client.global_learning_rate": 0.25,
        }
        defaults.update(values or {})
        self.values = defaults

    def get(self, key: str, default=None):
        return self.values.get(key, default)


class ZeroNoiseRng:
    def laplace(self, _location, _scale, size):
        return np.zeros(size)


def _client(model_path: Path, **kwargs) -> FederatedClient:
    return FederatedClient(
        str(model_path),
        config=DictConfig(),
        rng=ZeroNoiseRng(),
        **kwargs,
    )


def test_extract_gradients_applies_global_l1_clipping_without_mutation(tmp_path):
    client = _client(tmp_path / "model.pt")
    old_state = {
        "weight": torch.tensor([0.0, 0.0]),
        "counter": torch.tensor(1, dtype=torch.int64),
    }
    new_state = {
        "weight": torch.tensor([3.0, 4.0]),
        "counter": torch.tensor(2, dtype=torch.int64),
    }

    gradients = client.extract_gradients(old_state, new_state)

    assert set(gradients) == {"weight"}
    assert torch.allclose(
        gradients["weight"],
        torch.tensor([3.0 / 7.0, 4.0 / 7.0]),
    )
    assert torch.equal(new_state["weight"], torch.tensor([3.0, 4.0]))


def test_extract_gradients_rejects_incompatible_or_nonfinite_states(tmp_path):
    client = _client(tmp_path / "model.pt")

    with pytest.raises(ValueError, match="键不一致"):
        client.extract_gradients(
            {"weight": torch.zeros(1)},
            {"bias": torch.zeros(1)},
        )
    with pytest.raises(ValueError, match="形状不一致"):
        client.extract_gradients(
            {"weight": torch.zeros(1)},
            {"weight": torch.zeros(2)},
        )
    with pytest.raises(ValueError, match="NaN"):
        client.extract_gradients(
            {"weight": torch.zeros(1)},
            {"weight": torch.tensor([float("nan")])},
        )


def test_prepare_update_package_reports_privacy_contract_and_fingerprint(tmp_path):
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"federated-model")
    client = _client(model_path)

    package = client.prepare_update_package(
        {"weight": torch.tensor([0.0])},
        {"weight": torch.tensor([0.5])},
        num_samples=12,
        quality_weight=0.75,
        base_round=3,
    )

    assert package["num_samples"] == 12
    assert package["epsilon"] == 2.0
    assert package["clip_norm"] == 1.0
    assert package["privacy_mechanism"] == "laplace_l1"
    assert package["quality_weight"] == 0.75
    assert package["base_round"] == 3
    assert package["fingerprint"] == hashlib.sha256(b"federated-model").hexdigest()
    with pytest.raises(ValueError, match="num_samples"):
        client.prepare_update_package(
            {"weight": torch.tensor([0.0])},
            {"weight": torch.tensor([0.5])},
            num_samples=0,
        )
    with pytest.raises(ValueError, match="quality_weight"):
        client.prepare_update_package(
            {"weight": torch.tensor([0.0])},
            {"weight": torch.tensor([0.5])},
            num_samples=1,
            quality_weight="invalid",
        )
    with pytest.raises(ValueError, match="base_round"):
        client.prepare_update_package(
            {"weight": torch.tensor([0.0])},
            {"weight": torch.tensor([0.5])},
            num_samples=1,
            base_round=-1,
        )


def test_apply_global_update_uses_config_rate_and_preserves_file_on_failure(
    tmp_path,
):
    model_path = tmp_path / "model.pt"
    torch.save({"weight": torch.tensor([1.0])}, model_path)
    client = _client(model_path)

    assert client.apply_global_update({"weight": torch.tensor([2.0])}) is True
    updated = torch.load(model_path, map_location="cpu", weights_only=True)
    assert torch.allclose(updated["weight"], torch.tensor([1.5]))

    before = model_path.read_bytes()
    assert (
        client.apply_global_update(
            {"weight": torch.tensor([1.0, 2.0])},
        )
        is False
    )
    assert model_path.read_bytes() == before


def test_apply_global_update_retries_transient_sharing_conflict(tmp_path):
    model_path = tmp_path / "model.pt"
    torch.save({"weight": torch.tensor([1.0])}, model_path)
    client = _client(model_path)
    client._filesystem_retry_settings = FilesystemRetrySettings(2, 0)
    real_replace = os.replace
    attempts = 0

    def transient_replace(source, destination):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise PermissionError("simulated sharing conflict")
        return real_replace(source, destination)

    with patch(
        "yolov8.core.experimental.federated.federated_client.os.replace",
        side_effect=transient_replace,
    ):
        assert client.apply_global_update({"weight": torch.tensor([2.0])}) is True

    assert attempts == 2
    updated = torch.load(model_path, map_location="cpu", weights_only=True)
    assert torch.allclose(updated["weight"], torch.tensor([1.5]))


def test_client_rejects_invalid_privacy_configuration(tmp_path):
    with pytest.raises(ValueError, match="privacy_epsilon"):
        FederatedClient(
            str(tmp_path / "model.pt"),
            privacy_epsilon=0,
            config=DictConfig(),
        )
    with pytest.raises(ValueError, match="l1_clip_norm"):
        FederatedClient(
            str(tmp_path / "model.pt"),
            config=DictConfig(
                {
                    "experimental.federated.client.l1_clip_norm": 0,
                }
            ),
        )
