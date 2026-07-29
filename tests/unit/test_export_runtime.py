from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from yolov8.gui.widgets import export_runtime
from yolov8.gui.widgets.export_subprocess_protocol import (
    EXPORT_PROTOCOL_SCHEMA_VERSION,
    ExportSubprocessSettings,
    encode_export_protocol_line,
    parse_export_protocol_line,
)


def _request(tmp_path: Path, export_format: str = "onnx") -> export_runtime.ExportJobRequest:
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"weights")
    request_dir = tmp_path / "request"
    request_dir.mkdir()
    return export_runtime.ExportJobRequest(
        model_path=model_path,
        request_dir=request_dir,
        export_format=export_format,
        imgsz=32,
        half=False,
        device="cpu",
    )


def test_export_protocol_round_trip_and_rejects_invalid_json() -> None:
    line = encode_export_protocol_line(
        "result", {"staged_path": "model.onnx", "destination_name": "model.onnx"}
    )
    message = parse_export_protocol_line(line)

    assert message is not None
    assert message.kind == "result"
    assert message.payload["destination_name"] == "model.onnx"
    assert parse_export_protocol_line("ordinary log line") is None
    with pytest.raises(ValueError, match="invalid result"):
        parse_export_protocol_line("__YOLOV8_EXPORT_RESULT__|{")


def test_export_subprocess_settings_are_strict_and_config_backed() -> None:
    values = {
        "gui.defaults.export_page.process_poll_interval_ms": 25,
        "gui.defaults.export_page.process_terminate_timeout_ms": 500,
        "gui.defaults.export_page.subprocess_output_max_chars": 1000,
        "gui.defaults.export_page.staging_dir_name": ".stage",
        "gui.defaults.export_page.device": "auto",
    }
    config = SimpleNamespace(get=lambda key, default=None: values.get(key, default))

    settings = ExportSubprocessSettings.from_config(config)

    assert settings.poll_interval_seconds == 0.025
    assert settings.terminate_timeout_seconds == 0.5
    assert settings.staging_dir_name == ".stage"

    values.pop("gui.defaults.export_page.device")
    with pytest.raises(KeyError, match="device"):
        ExportSubprocessSettings.from_config(config)


def test_export_request_payload_validation(tmp_path) -> None:
    request = _request(tmp_path)
    payload = request.to_payload()

    restored = export_runtime.ExportJobRequest.from_payload(payload)

    assert restored == request
    payload["schema_version"] = EXPORT_PROTOCOL_SCHEMA_VERSION + 1
    with pytest.raises(ValueError, match="schema version"):
        export_runtime.ExportJobRequest.from_payload(payload)


def test_torchscript_adapter_artifact_suffix_is_accepted(tmp_path) -> None:
    artifact = tmp_path / "model.torchscript.pt"
    artifact.write_bytes(b"torchscript")

    assert export_runtime.valid_export_artifact("torchscript", artifact) is True


def test_export_artifact_size_includes_nested_directory_files(tmp_path) -> None:
    artifact = tmp_path / "model_openvino_model"
    nested = artifact / "nested"
    nested.mkdir(parents=True)
    (artifact / "model.xml").write_bytes(b"1234")
    (nested / "model.bin").write_bytes(b"123456")

    assert export_runtime.export_artifact_size_bytes(artifact) == 10


def test_execute_staged_export_rejects_missing_artifact(monkeypatch, tmp_path) -> None:
    request = _request(tmp_path)
    missing = request.request_dir / "missing.onnx"

    class FakeModel:
        def export(self, **_kwargs):
            return str(missing)

    monkeypatch.setattr(
        export_runtime,
        "_load_export_model",
        lambda *_args: (FakeModel(), False),
    )
    monkeypatch.setattr(
        export_runtime,
        "canonicalize_runtime_device_key",
        lambda _device: "cpu",
    )

    with pytest.raises(RuntimeError, match="valid artifact"):
        export_runtime.execute_staged_export(request)


def test_execute_staged_export_passes_isolated_output_to_bridge(monkeypatch, tmp_path) -> None:
    request = _request(tmp_path)
    calls = []

    class FakeBridge:
        def export(self, **kwargs):
            calls.append(kwargs)
            artifact_dir = Path(kwargs["project_dir"]) / kwargs["run_name"]
            artifact_dir.mkdir(parents=True)
            artifact = artifact_dir / "model.onnx"
            artifact.write_bytes(b"onnx")
            return str(artifact)

    monkeypatch.setattr(
        export_runtime,
        "_load_export_model",
        lambda *_args: (FakeBridge(), True),
    )
    monkeypatch.setattr(
        export_runtime,
        "canonicalize_runtime_device_key",
        lambda _device: "cpu",
    )

    artifact = export_runtime.execute_staged_export(request)

    assert artifact.path.is_relative_to(request.request_dir)
    assert calls[0]["project_dir"] == str((request.request_dir / "artifact").resolve())
    assert calls[0]["run_name"] == "result"


def test_atomic_publish_replaces_old_artifact_without_leaving_backup(tmp_path) -> None:
    staged = tmp_path / "stage" / "model.onnx"
    staged.parent.mkdir()
    staged.write_bytes(b"new")
    destination = tmp_path / "model.onnx"
    destination.write_bytes(b"old")

    published = export_runtime.publish_export_artifact(staged, destination)

    assert published == destination.resolve()
    assert destination.read_bytes() == b"new"
    assert not staged.exists()
    assert list(tmp_path.glob(".model.onnx.export-backup-*")) == []


def test_atomic_publish_restores_old_artifact_when_new_move_fails(monkeypatch, tmp_path) -> None:
    staged = tmp_path / "stage" / "model.onnx"
    staged.parent.mkdir()
    staged.write_bytes(b"new")
    destination = tmp_path / "model.onnx"
    destination.write_bytes(b"old")
    real_replace = export_runtime.os.replace

    def failing_replace(source, target):
        if Path(source) == staged.resolve() and Path(target) == destination.resolve():
            raise OSError("publish failed")
        return real_replace(source, target)

    monkeypatch.setattr(export_runtime.os, "replace", failing_replace)

    with pytest.raises(OSError, match="publish failed"):
        export_runtime.publish_export_artifact(staged, destination)

    assert destination.read_bytes() == b"old"
    assert staged.read_bytes() == b"new"
    assert list(tmp_path.glob(".model.onnx.export-backup-*")) == []
