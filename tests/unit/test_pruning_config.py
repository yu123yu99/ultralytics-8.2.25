from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from yolov8.optimization.pruning_config import (
    StructuralPruningConfig,
    load_structural_pruning_config,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CANONICAL_CONFIGS = (
    PROJECT_ROOT / "config.yaml",
    PROJECT_ROOT / "config.example.yaml",
    PROJECT_ROOT / "yolov8" / "config.yaml",
    PROJECT_ROOT / "yolov8" / "config" / "default_config.yaml",
)


class DictConfig:
    def __init__(self, data: dict):
        self.data = data

    def get(self, key: str, default=None):
        value = self.data
        for part in key.split("."):
            if not isinstance(value, dict) or part not in value:
                return default
            value = value[part]
        return value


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


@pytest.mark.parametrize("path", CANONICAL_CONFIGS)
def test_canonical_configs_define_verified_structural_pruning(path: Path) -> None:
    config = load_structural_pruning_config(
        DictConfig(yaml.safe_load(path.read_text(encoding="utf-8")))
    )

    assert config.default_ratio == 0.02
    assert config.minimum_ratio == 0.01
    assert config.maximum_ratio == 0.1
    assert config.round_to == 1
    assert config.global_pruning is True
    assert config.minimum_map50_retention == 0.95


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("default_ratio", True),
        ("default_ratio", 0.0),
        ("minimum_ratio", 0.2),
        ("maximum_ratio", 1.0),
        ("image_size", 321),
        ("image_size", True),
        ("round_to", 0),
        ("global_pruning", 1),
        ("device", "auto"),
        ("device", "cuda:x"),
        ("random_seed", True),
        ("random_seed", -1),
        ("minimum_parameter_reduction", 1.0),
        ("minimum_macs_reduction", float("nan")),
        ("minimum_file_reduction", -0.1),
        ("evaluation_batch", 0),
        ("evaluation_workers", True),
        ("evaluation_workers", -1),
        ("evaluation_device", "gpu"),
        ("evaluation_output_root", ""),
        ("minimum_baseline_map50", 0.0),
        ("minimum_map50_retention", 1.0),
    ],
)
def test_structural_pruning_config_rejects_invalid_values(
    field: str,
    value,
) -> None:
    with pytest.raises(ValueError):
        replace(make_config(), **{field: value})


def test_structural_pruning_config_validates_requested_ratio() -> None:
    config = make_config()

    assert config.validate_ratio(0.05) == 0.05
    with pytest.raises(ValueError, match="between"):
        config.validate_ratio(0.2)
    with pytest.raises(ValueError, match="finite"):
        config.validate_ratio("bad")


def test_loader_requires_complete_get_contract() -> None:
    class KeywordConfig:
        def get(self, _key, *, default):
            return default

    with pytest.raises(KeyError, match="missing"):
        load_structural_pruning_config(KeywordConfig())
    with pytest.raises(ValueError, match="provide get"):
        load_structural_pruning_config(object())
