from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from torch import nn
from ultralytics.nn.modules import C2f

from yolov8.optimization.pruning_config import StructuralPruningConfig
from yolov8.optimization.structural_pruning import (
    PrunableC2f,
    prune_structural_channels,
    replace_c2f_modules,
)


def make_config() -> StructuralPruningConfig:
    return StructuralPruningConfig(
        default_ratio=0.02,
        minimum_ratio=0.01,
        maximum_ratio=0.1,
        image_size=320,
        round_to=1,
        global_pruning=True,
        device="cpu",
        random_seed=0,
        minimum_parameter_reduction=0.005,
        minimum_macs_reduction=0.005,
        minimum_file_reduction=0.005,
        evaluation_batch=1,
        evaluation_workers=0,
        evaluation_device="cpu",
        evaluation_output_root="runs/pruning/validation",
        minimum_baseline_map50=0.01,
        minimum_map50_retention=0.95,
    )


def test_c2f_replacement_preserves_parameters_and_forward_values() -> None:
    torch.manual_seed(7)
    model = nn.Sequential(C2f(16, 16, n=1)).eval()
    inputs = torch.randn(1, 16, 32, 32)
    before_parameters = sum(parameter.numel() for parameter in model.parameters())
    with torch.inference_mode():
        expected = model(inputs)

    replaced = replace_c2f_modules(model)
    with torch.inference_mode():
        actual = model(inputs)

    assert replaced == 1
    assert isinstance(model[0], PrunableC2f)
    assert sum(parameter.numel() for parameter in model.parameters()) == before_parameters
    torch.testing.assert_close(actual, expected)
    assert replace_c2f_modules(model) == 0


def test_structural_pruning_physically_reduces_toy_model() -> None:
    model = nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1, bias=False),
        nn.BatchNorm2d(16),
        nn.SiLU(),
        nn.Conv2d(16, 16, 1),
    ).eval()
    config = replace(
        make_config(),
        image_size=32,
        minimum_ratio=0.01,
        maximum_ratio=0.5,
        minimum_parameter_reduction=0.001,
        minimum_macs_reduction=0.001,
    )

    metrics = prune_structural_channels(model, 0.1, "l1", config)

    assert metrics.pruned_parameters < metrics.original_parameters
    assert metrics.pruned_macs < metrics.original_macs
    assert metrics.parameter_reduction_ratio > 0
    assert metrics.macs_reduction_ratio > 0
    assert metrics.dependency_groups > 0
    output = model(torch.zeros(1, 3, 32, 32))
    assert output.shape[0] == 1
    assert 0 < output.shape[1] < 16
    assert output.shape[2:] == (32, 32)
    assert torch.isfinite(output).all()


@pytest.mark.parametrize("method", ["l2", "random"])
def test_structural_pruning_supports_configured_importance_methods(
    method: str,
) -> None:
    model = nn.Sequential(
        nn.Conv2d(3, 12, 1),
        nn.SiLU(),
        nn.Conv2d(12, 12, 1),
    )
    config = replace(
        make_config(),
        image_size=32,
        minimum_ratio=0.01,
        maximum_ratio=0.5,
        minimum_parameter_reduction=0.001,
        minimum_macs_reduction=0.001,
    )

    metrics = prune_structural_channels(model, 0.1, method, config)

    assert metrics.parameter_reduction_ratio > 0


def test_structural_pruning_rejects_invalid_method_and_unavailable_cuda(
    monkeypatch,
) -> None:
    model = nn.Sequential(nn.Conv2d(3, 8, 1))
    config = replace(
        make_config(),
        image_size=32,
        minimum_ratio=0.01,
        maximum_ratio=0.5,
        minimum_parameter_reduction=0.001,
        minimum_macs_reduction=0.001,
    )
    with pytest.raises(ValueError, match="pruning_method"):
        prune_structural_channels(model, 0.1, "unknown", config)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="unavailable"):
        prune_structural_channels(
            model,
            0.1,
            "l1",
            replace(config, device="cuda:0"),
        )
