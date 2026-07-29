# -*- coding: utf-8 -*-
import os
from unittest.mock import MagicMock, patch

import pytest

from yolov8.deployment.exporter_pipeline import (
    ModelExportPipeline,
    _config_bool,
    _validated_imgsz,
)


class BadPathLike(os.PathLike):
    def __fspath__(self):
        raise TypeError("bad path")


def test_exporter_pipeline_onnx_and_trt_success(tmp_path):
    pipeline = ModelExportPipeline()
    model_path = tmp_path / "dummy.pt"
    model_path.write_bytes(b"model")
    onnx_path = tmp_path / "dummy.onnx"
    engine_path = tmp_path / "dummy.engine"

    test_config = {
        "gui.defaults.deploy.export_onnx_enabled": True,
        "gui.defaults.deploy.trt_fp16_enabled": True,
    }

    def export_side_effect(format, **_kwargs):
        if format == "onnx":
            onnx_path.write_bytes(b"onnx")
            return str(onnx_path)
        if format == "engine":
            engine_path.write_bytes(b"engine")
            return str(engine_path)
        raise AssertionError(format)

    with patch("ultralytics.YOLO") as mock_yolo, patch("torch.cuda.is_available", return_value=True), patch.object(
        pipeline,
        "_cfg_get",
        side_effect=lambda key, default: test_config.get(key, default),
    ):
        mock_model = MagicMock()
        mock_model.export.side_effect = export_side_effect
        mock_yolo.return_value = mock_model

        res = pipeline.run_export_pipeline(str(model_path))

    assert res["status"] == "success"
    assert res["onnx_path"] == str(onnx_path)
    assert res["engine_path"] == str(engine_path)
    assert any("ONNX export success" in log for log in res["logs"])
    assert any("TensorRT export success" in log for log in res["logs"])


def test_exporter_pipeline_no_cuda_fallback(tmp_path):
    pipeline = ModelExportPipeline()
    model_path = tmp_path / "dummy.pt"
    model_path.write_bytes(b"model")
    onnx_path = tmp_path / "dummy.onnx"

    test_config = {
        "gui.defaults.deploy.export_onnx_enabled": True,
        "gui.defaults.deploy.trt_fp16_enabled": True,
    }

    with patch("ultralytics.YOLO") as mock_yolo, patch("torch.cuda.is_available", return_value=False), patch.object(
        pipeline,
        "_cfg_get",
        side_effect=lambda key, default: test_config.get(key, default),
    ):
        mock_model = MagicMock()

        def export_onnx(format, **_kw):
            assert format == "onnx"
            onnx_path.write_bytes(b"onnx")
            return str(onnx_path)

        mock_model.export.side_effect = export_onnx
        mock_yolo.return_value = mock_model

        res = pipeline.run_export_pipeline(str(model_path))

    assert res["status"] == "partial_success"
    assert res["onnx_path"] == str(onnx_path)
    assert res["engine_path"] is None
    assert any("TensorRT export warning" in log for log in res["logs"])


def test_exporter_pipeline_fails_when_onnx_artifact_is_missing(tmp_path):
    pipeline = ModelExportPipeline()
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"model")
    missing_onnx = tmp_path / "missing.onnx"

    test_config = {
        "gui.defaults.deploy.export_onnx_enabled": True,
        "gui.defaults.deploy.trt_fp16_enabled": False,
    }

    with patch("ultralytics.YOLO") as mock_yolo, patch.object(
        pipeline,
        "_cfg_get",
        side_effect=lambda key, default: test_config.get(key, default),
    ):
        mock_model = MagicMock()
        mock_model.export.return_value = str(missing_onnx)
        mock_yolo.return_value = mock_model

        res = pipeline.run_export_pipeline(str(model_path))

    assert res["status"] == "failed"
    assert res["onnx_path"] is None
    assert any("ONNX export failed" in log for log in res["logs"])


def test_exporter_pipeline_marks_partial_when_tensorrt_artifact_is_missing(tmp_path):
    pipeline = ModelExportPipeline()
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"model")
    onnx_path = tmp_path / "model.onnx"
    onnx_path.write_bytes(b"onnx")
    missing_engine = tmp_path / "missing.engine"

    test_config = {
        "gui.defaults.deploy.export_onnx_enabled": True,
        "gui.defaults.deploy.trt_fp16_enabled": True,
    }

    with patch("ultralytics.YOLO") as mock_yolo, patch("torch.cuda.is_available", return_value=True), patch.object(
        pipeline,
        "_cfg_get",
        side_effect=lambda key, default: test_config.get(key, default),
    ):
        mock_model = MagicMock()
        mock_model.export.side_effect = [str(onnx_path), str(missing_engine)]
        mock_yolo.return_value = mock_model

        res = pipeline.run_export_pipeline(str(model_path))

    assert res["status"] == "partial_success"
    assert res["onnx_path"] == str(onnx_path)
    assert res["engine_path"] is None
    assert any("TensorRT export failed" in log for log in res["logs"])


def test_exporter_pipeline_parses_string_false_without_loading_model(tmp_path):
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"model")
    pipeline = ModelExportPipeline(
        {
            "gui.defaults.deploy.export_onnx_enabled": "false",
            "gui.defaults.deploy.trt_fp16_enabled": "0",
        }
    )

    with patch("ultralytics.YOLO") as mock_yolo:
        result = pipeline.run_export_pipeline(str(model_path))

    assert result["status"] == "failed"
    assert result["error"] == "No deployment export format is enabled"
    mock_yolo.assert_not_called()


def test_exporter_pipeline_rejects_ambiguous_boolean_configuration(tmp_path):
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"model")
    pipeline = ModelExportPipeline(
        {
            "gui.defaults.deploy.export_onnx_enabled": "sometimes",
            "gui.defaults.deploy.trt_fp16_enabled": False,
        }
    )

    with patch("ultralytics.YOLO") as mock_yolo:
        result = pipeline.run_export_pipeline(str(model_path))

    assert result["status"] == "failed"
    assert "Invalid export configuration" in result["error"]
    mock_yolo.assert_not_called()


@pytest.mark.parametrize("kind", ["directory", "empty", "wrong_suffix"])
def test_exporter_pipeline_rejects_invalid_model_artifacts(tmp_path, kind):
    if kind == "directory":
        model_path = tmp_path / "model.pt"
        model_path.mkdir()
    elif kind == "empty":
        model_path = tmp_path / "model.pt"
        model_path.touch()
    else:
        model_path = tmp_path / "model.onnx"
        model_path.write_bytes(b"model")
    pipeline = ModelExportPipeline(
        {
            "gui.defaults.deploy.export_onnx_enabled": True,
            "gui.defaults.deploy.trt_fp16_enabled": False,
        }
    )

    with patch("ultralytics.YOLO") as mock_yolo:
        result = pipeline.run_export_pipeline(str(model_path))

    assert result["status"] == "failed"
    assert result["pt_path"] == str(model_path)
    assert result["logs"]
    mock_yolo.assert_not_called()


def test_exporter_pipeline_validates_and_forwards_two_dimensional_imgsz(tmp_path):
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"model")
    onnx_path = tmp_path / "model.onnx"
    pipeline = ModelExportPipeline(
        {
            "gui.defaults.deploy.export_onnx_enabled": True,
            "gui.defaults.deploy.trt_fp16_enabled": False,
            "optimization.imgsz": [320, 480],
        }
    )

    with patch("ultralytics.YOLO") as mock_yolo:
        model = MagicMock()

        def export(**kwargs):
            assert kwargs == {"format": "onnx", "imgsz": [320, 480]}
            onnx_path.write_bytes(b"onnx")
            return str(onnx_path)

        model.export.side_effect = export
        mock_yolo.return_value = model
        result = pipeline.run_export_pipeline(str(model_path))

    assert result["status"] == "success"
    assert result["onnx_path"] == str(onnx_path)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (True, True),
        (False, False),
        (1, True),
        (0, False),
        (" yes ", True),
        ("off", False),
    ],
)
def test_export_pipeline_boolean_parser_accepts_explicit_values(value, expected):
    assert _config_bool(value, "setting") is expected


@pytest.mark.parametrize("value", [2, -1, 0.5, "sometimes", None, object()])
def test_export_pipeline_boolean_parser_rejects_ambiguous_values(value):
    with pytest.raises(ValueError, match="explicit boolean"):
        _config_bool(value, "setting")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (640, 640),
        ("320", 320),
        ((320, 480), [320, 480]),
        ([640, 640], [640, 640]),
        (None, None),
    ],
)
def test_export_pipeline_image_size_parser_accepts_valid_values(value, expected):
    assert _validated_imgsz(value) == expected


@pytest.mark.parametrize(
    "value",
    [True, 0, -1, "bad", [640], [640, 0], [640, True], 640.0, object()],
)
def test_export_pipeline_image_size_parser_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="optimization.imgsz"):
        _validated_imgsz(value)


def test_exporter_pipeline_handles_bad_pathlike_and_model_load_failure(tmp_path):
    pipeline = ModelExportPipeline(
        {
            "gui.defaults.deploy.export_onnx_enabled": True,
            "gui.defaults.deploy.trt_fp16_enabled": False,
        }
    )

    bad_path = pipeline.run_export_pipeline(BadPathLike())
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"model")
    with patch("ultralytics.YOLO", side_effect=RuntimeError("load failed")):
        load_failure = pipeline.run_export_pipeline(str(model_path))

    assert bad_path["status"] == "failed"
    assert "bad path" in bad_path["error"]
    assert load_failure["status"] == "failed"
    assert "load failed" in load_failure["error"]
    assert load_failure["logs"]


def test_exporter_pipeline_trt_only_no_cuda_is_structured_failure(tmp_path):
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"model")
    pipeline = ModelExportPipeline(
        {
            "gui.defaults.deploy.export_onnx_enabled": False,
            "gui.defaults.deploy.trt_fp16_enabled": True,
        }
    )

    with patch("ultralytics.YOLO", return_value=MagicMock()), patch(
        "torch.cuda.is_available",
        return_value=False,
    ):
        result = pipeline.run_export_pipeline(str(model_path))

    assert result["status"] == "failed"
    assert result["onnx_path"] is None
    assert result["engine_path"] is None
    assert "CUDA device is unavailable" in result["error"]


def test_exporter_pipeline_rejects_invalid_image_size_before_model_load(tmp_path):
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"model")
    pipeline = ModelExportPipeline(
        {
            "gui.defaults.deploy.export_onnx_enabled": True,
            "gui.defaults.deploy.trt_fp16_enabled": False,
            "optimization.imgsz": [640, 0],
        }
    )

    with patch("ultralytics.YOLO") as mock_yolo:
        result = pipeline.run_export_pipeline(str(model_path))

    assert result["status"] == "failed"
    assert "optimization.imgsz" in result["error"]
    mock_yolo.assert_not_called()
