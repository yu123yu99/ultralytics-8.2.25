from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from yolov8.optimization import pruning_artifact as module
from yolov8.optimization.pruning_artifact import (
    save_pruned_checkpoint_atomically,
    validate_pruned_checkpoint,
)
from yolov8.utils.common.filesystem_retry import FilesystemRetrySettings


class CheckpointWrapper:
    def __init__(self, model: nn.Module):
        self.model = model

    def save(self, path: str) -> None:
        torch.save(self.model, path)


def load_wrapper(path: str):
    return SimpleNamespace(
        model=torch.load(path, map_location="cpu", weights_only=False)
    )


def make_source(path: Path) -> int:
    path.write_bytes(b"s" * 500_000)
    return sum(
        parameter.numel()
        for parameter in nn.Sequential(nn.Conv2d(3, 8, 1)).parameters()
    )


def test_atomic_pruned_checkpoint_is_reloaded_before_publication(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.pt"
    original_parameters = make_source(source)
    model = nn.Sequential(nn.Conv2d(3, 4, 1))
    expected_parameters = sum(parameter.numel() for parameter in model.parameters())
    target = tmp_path / "pruned.pt"
    validations = []

    metadata = save_pruned_checkpoint_atomically(
        CheckpointWrapper(model),
        target,
        source,
        original_parameters=original_parameters,
        expected_pruned_parameters=expected_parameters,
        image_size=32,
        minimum_file_reduction=0.01,
        loader_factory=load_wrapper,
        additional_validator=lambda path: validations.append(path),
    )

    assert metadata.path == target.resolve()
    assert metadata.pruned_parameters == expected_parameters
    assert metadata.parameter_reduction_ratio > 0
    assert metadata.file_reduction_ratio > 0
    assert validations and ".tmp.pt" in validations[0].name
    assert target.is_file()
    assert list(tmp_path.glob(".*.tmp.pt")) == []


def test_atomic_failure_preserves_existing_destination_and_cleans_temp(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.pt"
    original_parameters = make_source(source)
    target = tmp_path / "pruned.pt"
    target.write_bytes(b"previous-valid-artifact")
    model = nn.Sequential(nn.Conv2d(3, 4, 1))
    expected_parameters = sum(parameter.numel() for parameter in model.parameters())

    def reject(_path: Path) -> None:
        raise RuntimeError("quality rejected")

    with pytest.raises(RuntimeError, match="quality rejected"):
        save_pruned_checkpoint_atomically(
            CheckpointWrapper(model),
            target,
            source,
            original_parameters=original_parameters,
            expected_pruned_parameters=expected_parameters,
            image_size=32,
            minimum_file_reduction=0.01,
            loader_factory=load_wrapper,
            additional_validator=reject,
        )

    assert target.read_bytes() == b"previous-valid-artifact"
    assert list(tmp_path.glob(".*.tmp.pt")) == []


def test_pruned_checkpoint_commit_retries_transient_sharing_conflict(
    tmp_path,
    monkeypatch,
) -> None:
    source = tmp_path / "source.pt"
    original_parameters = make_source(source)
    model = nn.Sequential(nn.Conv2d(3, 4, 1))
    expected_parameters = sum(parameter.numel() for parameter in model.parameters())
    target = tmp_path / "pruned.pt"
    real_replace = os.replace
    attempts = 0

    def transient_replace(source_path, destination_path):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise PermissionError("simulated sharing conflict")
        return real_replace(source_path, destination_path)

    monkeypatch.setattr(module.os, "replace", transient_replace)

    metadata = save_pruned_checkpoint_atomically(
        CheckpointWrapper(model),
        target,
        source,
        original_parameters=original_parameters,
        expected_pruned_parameters=expected_parameters,
        image_size=32,
        minimum_file_reduction=0.01,
        loader_factory=load_wrapper,
        filesystem_retry_settings=FilesystemRetrySettings(2, 0),
    )

    assert attempts == 2
    assert metadata.path == target.resolve()
    assert target.is_file()


def test_pruned_checkpoint_persistent_conflict_preserves_existing_target(
    tmp_path,
    monkeypatch,
) -> None:
    source = tmp_path / "source.pt"
    original_parameters = make_source(source)
    model = nn.Sequential(nn.Conv2d(3, 4, 1))
    expected_parameters = sum(parameter.numel() for parameter in model.parameters())
    target = tmp_path / "pruned.pt"
    target.write_bytes(b"previous-pruned-model")
    attempts = 0

    def persistent_conflict(_source, _destination):
        nonlocal attempts
        attempts += 1
        raise PermissionError("simulated persistent sharing conflict")

    monkeypatch.setattr(module.os, "replace", persistent_conflict)

    with pytest.raises(PermissionError):
        save_pruned_checkpoint_atomically(
            CheckpointWrapper(model),
            target,
            source,
            original_parameters=original_parameters,
            expected_pruned_parameters=expected_parameters,
            image_size=32,
            minimum_file_reduction=0.01,
            loader_factory=load_wrapper,
            filesystem_retry_settings=FilesystemRetrySettings(2, 0),
        )

    assert attempts == 2
    assert target.read_bytes() == b"previous-pruned-model"
    assert not list(tmp_path.glob(".*.tmp.pt"))


def test_pruned_checkpoint_validator_rejects_invalid_contracts(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.pt"
    original_parameters = make_source(source)
    artifact = tmp_path / "artifact.pt"
    model = nn.Sequential(nn.Conv2d(3, 4, 1))
    torch.save(model, artifact)
    expected_parameters = sum(parameter.numel() for parameter in model.parameters())

    with pytest.raises(RuntimeError, match="does not match"):
        validate_pruned_checkpoint(
            artifact,
            source,
            original_parameters=original_parameters,
            expected_pruned_parameters=expected_parameters + 1,
            image_size=32,
            minimum_file_reduction=0.0,
            loader_factory=load_wrapper,
        )
    with pytest.raises(RuntimeError, match="original"):
        validate_pruned_checkpoint(
            source,
            source,
            original_parameters=original_parameters,
            expected_pruned_parameters=expected_parameters,
            image_size=32,
            minimum_file_reduction=0.0,
            loader_factory=load_wrapper,
        )
    with pytest.raises(ValueError, match=r"\.pt"):
        save_pruned_checkpoint_atomically(
            CheckpointWrapper(model),
            tmp_path / "artifact.bin",
            source,
            original_parameters=original_parameters,
            expected_pruned_parameters=expected_parameters,
            image_size=32,
            minimum_file_reduction=0.0,
            loader_factory=load_wrapper,
        )
