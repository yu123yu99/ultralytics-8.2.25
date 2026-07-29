from pathlib import Path
import tempfile

import cv2
import numpy as np
import pytest

import yolov8.utils.yolo_legacy_runtime as legacy_runtime_module
from yolov8.utils.yolo_legacy_runtime import create_legacy_predict_adapter
from yolov8.utils.yolo_legacy_runtime_results import LegacyPredictResult, LegacyRuntimeInfo


def _adapter(tmp_path: Path):
    runtime = LegacyRuntimeInfo(family="yolov5", display_name="YOLOv5")
    return create_legacy_predict_adapter(runtime, tmp_path / "weights.pt")


def test_numpy_source_is_removed_after_success(tmp_path, monkeypatch) -> None:
    observed: list[Path] = []

    def fake_predict(*args, **kwargs):
        source_path = Path(kwargs["source"])
        observed.append(source_path)
        assert source_path.is_file()
        return LegacyPredictResult(results=["result"], stdout="", command=[])

    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(legacy_runtime_module, "run_legacy_prediction", fake_predict)

    results = _adapter(tmp_path).predict(np.zeros((8, 8, 3), dtype=np.uint8))

    assert results == ["result"]
    assert len(observed) == 1
    assert not observed[0].exists()


def test_numpy_source_is_removed_when_prediction_fails(tmp_path, monkeypatch) -> None:
    observed: list[Path] = []

    def fake_predict(*args, **kwargs):
        source_path = Path(kwargs["source"])
        observed.append(source_path)
        assert source_path.is_file()
        raise RuntimeError("legacy runtime failed")

    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(legacy_runtime_module, "run_legacy_prediction", fake_predict)

    with pytest.raises(RuntimeError, match="legacy runtime failed"):
        _adapter(tmp_path).predict(np.zeros((8, 8, 3), dtype=np.uint8))

    assert len(observed) == 1
    assert not observed[0].exists()


def test_numpy_source_rejects_failed_image_encoding(tmp_path, monkeypatch) -> None:
    runtime_called = False

    def fake_predict(*args, **kwargs):
        nonlocal runtime_called
        runtime_called = True
        return LegacyPredictResult(results=[], stdout="", command=[])

    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(cv2, "imwrite", lambda *args, **kwargs: False)
    monkeypatch.setattr(legacy_runtime_module, "run_legacy_prediction", fake_predict)

    with pytest.raises(OSError, match="Failed to encode legacy prediction frame"):
        _adapter(tmp_path).predict(np.zeros((8, 8, 3), dtype=np.uint8))

    assert runtime_called is False
    assert list((tmp_path / "yolov8_legacy_predict_frames").glob("*.jpg")) == []
