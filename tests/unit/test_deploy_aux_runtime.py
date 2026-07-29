from __future__ import annotations

import json
from pathlib import Path

import pytest

from yolov8.gui.widgets.deploy_aux_runtime import (
    DeployAuxJobRequest,
    execute_field_package,
    execute_midas_export,
    execute_trt_tune,
    publish_field_package_result,
    publish_midas_export_result,
    publish_trt_tune_result,
)
from yolov8.utils.common.filesystem_retry import FilesystemRetrySettings


def _request(tmp_path: Path, kind: str, parameters: dict) -> DeployAuxJobRequest:
    request_dir = tmp_path / f"request-{kind}"
    request_dir.mkdir()
    return DeployAuxJobRequest(kind, request_dir, tmp_path, parameters)


def _retry() -> FilesystemRetrySettings:
    return FilesystemRetrySettings(1, 0)


def test_trt_job_publishes_best_engine_and_rewrites_recommendations(tmp_path) -> None:
    model = tmp_path / "model.pt"
    image = tmp_path / "image.jpg"
    model.write_bytes(b"model")
    image.write_bytes(b"image")
    request = _request(
        tmp_path,
        "trt_tune",
        {
            "model_path": str(model),
            "test_image": str(image),
            "precisions": ["fp16"],
            "num_runs": 2,
            "warmup_runs": 0,
            "workspace_sizes_gb": [2, 4],
        },
    )
    calls = []

    class FakeTuner:
        def __init__(self, model_path: str) -> None:
            self.model_path = Path(model_path)
            self.results = []
            self.failed_results = []

        def auto_tune(self, **kwargs):
            calls.append(kwargs)
            first = self.model_path.with_suffix(".fp16.ws2.engine")
            best = self.model_path.with_suffix(".fp16.ws4.engine")
            first.write_bytes(b"first")
            best.write_bytes(b"best")
            self.results = [
                {
                    "success": True,
                    "precision": "fp16",
                    "workspace_gb": 2,
                    "fps": 10.0,
                    "engine_path": str(first),
                },
                {
                    "success": True,
                    "precision": "fp16",
                    "workspace_gb": 4,
                    "fps": 20.0,
                    "engine_path": str(best),
                },
            ]
            return self.results[-1]

    result = execute_trt_tune(
        request,
        progress=lambda *_args: None,
        tuner_factory=FakeTuner,
    )
    published = publish_trt_tune_result(request, result, _retry())

    assert calls[0]["workspace_sizes"] == (2, 4)
    assert calls[0]["warmup_runs"] == 0
    assert Path(published["engine_path"]).read_bytes() == b"best"
    recommendation = json.loads(
        Path(published["recommendations_path"]).read_text(encoding="utf-8")
    )
    assert recommendation["best_config"]["engine_path"] == published["engine_path"]
    assert recommendation["all_results"][0]["retained"] is False
    assert "engine_path" not in recommendation["all_results"][0]
    assert recommendation["all_results"][1]["retained"] is True


def test_trt_job_without_runtime_reports_evidence_and_publishes_nothing(tmp_path) -> None:
    model = tmp_path / "model.pt"
    image = tmp_path / "image.jpg"
    model.write_bytes(b"model")
    image.write_bytes(b"image")
    request = _request(
        tmp_path,
        "trt_tune",
        {
            "model_path": str(model),
            "test_image": str(image),
            "precisions": ["fp16"],
            "num_runs": 1,
            "warmup_runs": 0,
            "workspace_sizes_gb": [2],
        },
    )

    class UnavailableTuner:
        results = []
        failed_results = [{"error": "TensorRT is not installed"}]

        def __init__(self, _model_path: str) -> None:
            pass

        def auto_tune(self, **_kwargs):
            return None

    with pytest.raises(RuntimeError, match="TensorRT is not installed"):
        execute_trt_tune(
            request,
            progress=lambda *_args: None,
            tuner_factory=UnavailableTuner,
        )

    assert not list(tmp_path.glob("*.engine"))
    assert not list(tmp_path.glob("*recommendations.json"))


def test_midas_onnx_fallback_removes_stale_engine_transactionally(tmp_path) -> None:
    destination = tmp_path / "depth"
    destination.mkdir()
    (destination / "midas_small.onnx").write_bytes(b"old-onnx")
    (destination / "midas_small.engine").write_bytes(b"stale-engine")
    request = _request(
        tmp_path,
        "midas_export",
        {
            "repository": "example/repo",
            "hub_model": "Small",
            "model_name": "midas_small",
            "input_size": [32, 32],
            "opset": 12,
            "fp16": True,
            "workspace_gb": 2,
            "destination_dir": str(destination),
        },
    )

    class FakeModel:
        def cpu(self):
            return self

        def eval(self):
            return self

    class FakeExporter:
        def __init__(self, export_dir: str, progress_cb) -> None:
            self.export_dir = Path(export_dir)
            self.export_dir.mkdir(parents=True)
            self.progress_cb = progress_cb

        def export_onnx(self, _model, **_kwargs):
            path = self.export_dir / "midas_small.onnx"
            path.write_bytes(b"new-onnx")
            return path

        def export_tensorrt(self, _path, **_kwargs):
            return None

    result = execute_midas_export(
        request,
        progress=lambda *_args: None,
        model_loader=lambda *_args, **_kwargs: FakeModel(),
        exporter_factory=FakeExporter,
    )
    onnx, engine = publish_midas_export_result(request, result, _retry())

    assert onnx.read_bytes() == b"new-onnx"
    assert engine is None
    assert not (destination / "midas_small.engine").exists()


def test_field_package_stages_then_publishes_with_portable_manifest(tmp_path) -> None:
    model = tmp_path / "model.pt"
    config = tmp_path / "config.yaml"
    model.write_bytes(b"model")
    config.write_text("prediction: {}\n", encoding="utf-8")
    destination = tmp_path / "deliveries"
    request = _request(
        tmp_path,
        "field_package",
        {
            "model_path": str(model),
            "config_path": str(config),
            "package_name": "site-package",
            "destination_root": str(destination),
            "include_health": False,
            "compress": True,
        },
    )
    result = execute_field_package(request, progress=lambda *_args: None)
    package = publish_field_package_result(request, result, _retry())

    package_dir = Path(package.package_dir)
    manifest = json.loads((package_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["model"] == "模型/model.pt"
    assert (package_dir / manifest["model"]).read_bytes() == b"model"
    assert Path(package.zip_path).is_file()
    assert not request.request_dir.joinpath("artifacts", "site-package").exists()
