from __future__ import annotations

from pathlib import Path

import pytest
import torch

from yolov8.optimization.precision_artifact import (
    ensure_cuda_export_device,
    validate_fp16_torchscript_artifact,
)


def test_cuda_export_device_validation(monkeypatch) -> None:
    with pytest.raises(ValueError, match="device"):
        ensure_cuda_export_device(True)
    with pytest.raises(ValueError, match="negative"):
        ensure_cuda_export_device(-1)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="requires"):
        ensure_cuda_export_device(0)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with pytest.raises(RuntimeError, match="unavailable"):
        ensure_cuda_export_device(1)
    assert ensure_cuda_export_device(0) == 0


def test_fp16_torchscript_artifact_accepts_half_parameters(
    tmp_path: Path,
    monkeypatch,
) -> None:
    artifact_path = tmp_path / "model.torchscript"
    artifact_path.write_bytes(b"torchscript")
    model = torch.nn.Sequential(
        torch.nn.Linear(4, 2),
        torch.nn.Linear(2, 1),
    ).half()
    monkeypatch.setattr(torch.jit, "load", lambda *_args, **_kwargs: model)

    artifact = validate_fp16_torchscript_artifact(artifact_path)

    assert artifact.path == artifact_path
    assert artifact.fp16_parameter_count == 4
    assert artifact.parameter_dtype_counts == {"torch.float16": 4}


def test_fp16_torchscript_artifact_rejects_missing_unloadable_and_wrong_dtype(
    tmp_path: Path,
    monkeypatch,
) -> None:
    with pytest.raises(RuntimeError, match="未生成"):
        validate_fp16_torchscript_artifact(tmp_path / "missing.torchscript")

    artifact_path = tmp_path / "model.torchscript"
    artifact_path.write_bytes(b"torchscript")
    monkeypatch.setattr(
        torch.jit,
        "load",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            ValueError("invalid script")
        ),
    )
    with pytest.raises(RuntimeError, match="无法加载"):
        validate_fp16_torchscript_artifact(artifact_path)

    monkeypatch.setattr(
        torch.jit,
        "load",
        lambda *_args, **_kwargs: torch.nn.Identity(),
    )
    with pytest.raises(RuntimeError, match="不包含"):
        validate_fp16_torchscript_artifact(artifact_path)

    monkeypatch.setattr(
        torch.jit,
        "load",
        lambda *_args, **_kwargs: torch.nn.Linear(2, 1).float(),
    )
    with pytest.raises(RuntimeError, match="未生成纯 FP16"):
        validate_fp16_torchscript_artifact(artifact_path)
