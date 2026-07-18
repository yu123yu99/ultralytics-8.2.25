from __future__ import annotations

import importlib

import pytest

from yolov8.core.tensorrt_tuner import TensorRTTuner
from yolov8.utils.common.format_utils import format_file_size


@pytest.mark.parametrize(
    "module_name",
    [
        "yolov8.governance.ops_governance",
        "yolov8.utils.ops_feature_hub_compat_core",
        "yolov8.utils.ops_feature_hub_records",
        "yolov8.utils.ops_multi_site_batch_shared",
    ],
)
def test_dynamic_facade_exports_are_valid_and_resolvable(module_name: str) -> None:
    module = importlib.import_module(module_name)

    assert isinstance(module.__all__, (list, tuple))
    assert module.__all__
    assert all(isinstance(name, str) for name in module.__all__)
    assert all(hasattr(module, name) for name in module.__all__)


def test_file_size_units_distinguish_binary_and_decimal_scales() -> None:
    assert format_file_size(1024, binary=True) == "1.0 KiB"
    assert format_file_size(1000, binary=False) == "1.0 KB"
    assert format_file_size(1024**2, binary=True) == "1.0 MiB"
    assert format_file_size(1000**2, binary=False) == "1.0 MB"


def test_tensorrt_tuner_default_search_space_is_fresh_per_call(monkeypatch, tmp_path) -> None:
    tuner = TensorRTTuner(str(tmp_path / "model.pt"))
    calls = []

    def fake_benchmark_config(**kwargs):
        calls.append(kwargs)
        return {
            "success": True,
            "precision": kwargs["precision"],
            "workspace_gb": kwargs["workspace_gb"],
            "fps": float(kwargs["workspace_gb"]),
        }

    monkeypatch.setattr(tuner, "benchmark_config", fake_benchmark_config)

    first = tuner.auto_tune("test.jpg", num_runs=2)
    second = tuner.auto_tune("test.jpg", num_runs=3)

    assert first["workspace_gb"] == 8
    assert second["workspace_gb"] == 8
    assert len(calls) == 12
    assert {call["precision"] for call in calls} == {"fp32", "fp16"}
    assert {call["workspace_gb"] for call in calls} == {2, 4, 8}
