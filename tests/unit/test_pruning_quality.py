from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from yolov8.optimization.pruning_config import StructuralPruningConfig
from yolov8.optimization.pruning_quality import evaluate_pruning_quality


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


class EvaluatedWrapper:
    def __init__(self, map50: float, calls: list):
        self.map50 = map50
        self.calls = calls

    def val(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(box=SimpleNamespace(map50=self.map50))


def test_quality_gate_measures_retention_and_forwards_evaluation_contract(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.pt"
    pruned = tmp_path / "pruned.pt"
    dataset = tmp_path / "data.yaml"
    source.write_bytes(b"source")
    pruned.write_bytes(b"pruned")
    dataset.write_text("path: .\n", encoding="utf-8")
    calls = []
    values = {str(source): 0.8, str(pruned): 0.77}

    metrics = evaluate_pruning_quality(
        source,
        pruned,
        dataset,
        make_config(),
        loader_factory=lambda path: EvaluatedWrapper(values[path], calls),
    )

    assert metrics.baseline_map50 == 0.8
    assert metrics.pruned_map50 == 0.77
    assert metrics.map50_retention == pytest.approx(0.9625)
    assert metrics.map50_drop == pytest.approx(0.03)
    assert len(calls) == 2
    assert all(call["data"] == str(dataset) for call in calls)
    assert all(call["imgsz"] == 320 for call in calls)
    assert all(call["plots"] is False for call in calls)


def test_quality_gate_rejects_low_baseline_and_excessive_drop(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.pt"
    pruned = tmp_path / "pruned.pt"
    dataset = tmp_path / "data.yaml"
    source.write_bytes(b"source")
    pruned.write_bytes(b"pruned")
    dataset.write_text("path: .\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="基线"):
        evaluate_pruning_quality(
            source,
            pruned,
            dataset,
            make_config(),
            loader_factory=lambda _path: EvaluatedWrapper(0.001, []),
        )

    values = {str(source): 0.8, str(pruned): 0.6}
    with pytest.raises(RuntimeError, match="保留率"):
        evaluate_pruning_quality(
            source,
            pruned,
            dataset,
            make_config(),
            loader_factory=lambda path: EvaluatedWrapper(values[path], []),
        )


def test_quality_gate_validates_inputs_and_metric_shape(tmp_path: Path) -> None:
    source = tmp_path / "source.pt"
    pruned = tmp_path / "pruned.pt"
    dataset = tmp_path / "data.yaml"
    source.write_bytes(b"source")
    pruned.write_bytes(b"pruned")
    dataset.write_text("path: .\n", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="数据集"):
        evaluate_pruning_quality(
            source,
            pruned,
            tmp_path / "missing.yaml",
            make_config(),
        )

    class InvalidWrapper:
        def val(self, **_kwargs):
            return {"metrics": {"mAP50": True}}

    with pytest.raises(RuntimeError, match="mAP50"):
        evaluate_pruning_quality(
            source,
            pruned,
            dataset,
            replace(make_config(), minimum_map50_retention=0.5),
            loader_factory=lambda _path: InvalidWrapper(),
        )
