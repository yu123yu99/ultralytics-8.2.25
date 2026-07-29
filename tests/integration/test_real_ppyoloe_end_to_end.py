"""Opt-in real PP-YOLOE training, validation, and ONNX acceptance."""
from __future__ import annotations

import math
import os
from pathlib import Path

import pytest

from yolov8.config.config_utils import GUIConfigManager
from yolov8.utils.yolo_ppyoloe_export_smoke import run_ppyoloe_export_smoke
from yolov8.utils.yolo_ppyoloe_smoke import run_ppyoloe_runtime_smoke


pytestmark = pytest.mark.skipif(
    os.getenv("YOLOV8_RUN_REAL_PPYOLOE_TESTS") != "1",
    reason="set YOLOV8_RUN_REAL_PPYOLOE_TESTS=1 to run real PP-YOLOE acceptance",
)


def _assert_metrics(metrics: dict[str, float]) -> None:
    required = {"mAP50", "mAP50-95", "Precision", "Recall"}
    assert required.issubset(metrics)
    assert all(math.isfinite(float(metrics[name])) for name in required)


def test_real_ppyoloe_training_validation_and_onnx_runtime_cycle():
    project_root = Path(__file__).resolve().parents[2]
    config = GUIConfigManager()

    smoke = run_ppyoloe_runtime_smoke(
        config=config,
        project_root=project_root,
    )
    trained_weights = Path(smoke.trained_weights)
    assert Path(smoke.dataset_yaml).is_file()
    assert Path(smoke.source_weights).is_file()
    assert Path(smoke.train_save_dir).is_dir()
    assert trained_weights.is_file()
    assert trained_weights.stat().st_size >= int(
        config.get("ecosystem_runtime.ppyoloe.acceptance.trained_weights_minimum_bytes")
    )
    assert smoke.device in {"cpu", "0"}
    _assert_metrics(smoke.pre_validation_metrics)
    _assert_metrics(smoke.post_validation_metrics)

    exported = run_ppyoloe_export_smoke(
        config=config,
        project_root=project_root,
    )
    validation = exported.onnx_validation
    assert Path(exported.output_path).is_file()
    assert validation is not None
    assert validation.graph_node_count > 0
    assert validation.output_element_count > 0
    assert validation.all_outputs_finite is True
    assert validation.reference_compared is True
    assert "CPUExecutionProvider" in validation.providers
