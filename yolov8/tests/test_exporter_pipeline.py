# -*- coding: utf-8 -*-
from unittest.mock import MagicMock, patch

from yolov8.deployment.exporter_pipeline import ModelExportPipeline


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
