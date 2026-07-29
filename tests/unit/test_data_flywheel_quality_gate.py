from types import ModuleType
import sys

import numpy as np
import cv2
import pytest

from yolov8.data.data_flywheel import (
    DataFlywheel,
    FlywheelCancelledError,
    FlywheelReport,
)


def test_data_flywheel_blocks_sample_when_quality_validator_raises(monkeypatch, tmp_path):
    image_path = tmp_path / "sample.jpg"
    label_path = tmp_path / "sample.txt"
    cv2.imwrite(str(image_path), np.zeros((16, 16, 3), dtype=np.uint8))
    label_path.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    validator_module = ModuleType("yolov8.data.dataset_validator")

    class RaisingDatasetPurityValidator:
        def __init__(self, cfg=None):
            self.cfg = cfg

        def validate_label_file(self, _label_path):
            raise RuntimeError("validator unavailable")

    validator_module.DatasetPurityValidator = RaisingDatasetPurityValidator
    monkeypatch.setitem(sys.modules, "yolov8.data.dataset_validator", validator_module)

    output_dir = tmp_path / "curated"
    report = FlywheelReport()
    flywheel = DataFlywheel(cfg=None)

    flywheel._step3_validate_and_commit(
        [{"image_path": str(image_path), "label_path": str(label_path)}],
        str(output_dir),
        report,
    )

    assert report.passed_validation == 0
    assert report.failed_validation == 1
    assert report.errors
    assert not (output_dir / "images" / image_path.name).exists()
    assert not (output_dir / "labels" / label_path.name).exists()


def test_data_flywheel_cancellation_stops_before_next_stage(
    monkeypatch,
    tmp_path,
):
    flywheel = DataFlywheel(cfg=None)
    flywheel._report_dir = tmp_path / "reports"
    state = {"stop": False}
    called_stages: list[str] = []
    announced_steps: list[int] = []

    def mine(*_args, **_kwargs):
        called_stages.append("mine")
        state["stop"] = True
        return ["sample.jpg"]

    def label(*_args, **_kwargs):
        called_stages.append("label")
        return []

    monkeypatch.setattr(flywheel, "_step1_mine", mine)
    monkeypatch.setattr(flywheel, "_step2_label_and_verify", label)

    with pytest.raises(FlywheelCancelledError, match="已取消"):
        flywheel.run_cycle(
            "candidates",
            "output",
            should_cancel=lambda: state["stop"],
            on_step=announced_steps.append,
        )

    assert called_stages == ["mine"]
    assert announced_steps == [0]
    assert not (tmp_path / "reports").exists()
