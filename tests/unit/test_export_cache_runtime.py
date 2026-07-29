from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from yolov8.deployment.export_cache import (
    EXPORT_CACHE_SCHEMA_VERSION,
    build_artifact_integrity,
    build_export_request_snapshot,
    export_request_digest,
    verify_artifact_integrity,
    write_json_atomic,
)


class DictConfig:
    def __init__(self, values=None):
        self.values = values or {}

    def get(self, key, default=None):
        return self.values.get(key, default)


class Logger:
    def __init__(self):
        self.warnings: list[str] = []
        self.info_messages: list[str] = []

    def warning(self, message, *args, **_kwargs):
        self.warnings.append(str(message) % args if args else str(message))

    def info(self, message, *args, **_kwargs):
        self.info_messages.append(str(message) % args if args else str(message))


def _metadata(source: Path, artifact: Path, config=None) -> dict:
    config = config or DictConfig()
    request = build_export_request_snapshot(config, ["onnx"])
    return {
        "schema_version": EXPORT_CACHE_SCHEMA_VERSION,
        "model_hash": hashlib.sha256(source.read_bytes()).hexdigest(),
        "formats": ["onnx"],
        "artifacts": {"onnx": str(artifact)},
        "artifact_integrity": {
            "onnx": build_artifact_integrity(artifact),
        },
        "export_request": request,
        "export_request_sha256": export_request_digest(request),
    }


def test_file_integrity_detects_same_size_content_tampering(tmp_path):
    artifact = tmp_path / "model.onnx"
    artifact.write_bytes(b"original")
    expected = build_artifact_integrity(artifact)

    artifact.write_bytes(b"tampered")
    valid, reason = verify_artifact_integrity(artifact, expected)

    assert valid is False
    assert "SHA-256" in reason


def test_directory_integrity_tracks_inventory_and_rejects_symlinks(
    tmp_path,
    monkeypatch,
):
    artifact = tmp_path / "model_openvino_model"
    artifact.mkdir()
    (artifact / "model.xml").write_text("<net />", encoding="utf-8")
    expected = build_artifact_integrity(artifact)
    (artifact / "model.bin").write_bytes(b"weights")

    valid, _reason = verify_artifact_integrity(artifact, expected)
    assert valid is False

    link = artifact / "linked.xml"
    try:
        link.symlink_to(artifact / "model.xml")
    except (OSError, NotImplementedError):
        link.write_text("simulated link", encoding="utf-8")
        original_is_symlink = Path.is_symlink
        monkeypatch.setattr(
            Path,
            "is_symlink",
            lambda path: path == link or original_is_symlink(path),
        )
    with pytest.raises(ValueError, match="symbolic link"):
        build_artifact_integrity(artifact)


def test_export_request_digest_changes_with_effective_settings():
    baseline = build_export_request_snapshot(
        DictConfig({"optimization.imgsz": 640}),
        ["onnx"],
    )
    changed = build_export_request_snapshot(
        DictConfig({"optimization.imgsz": 960}),
        ["onnx"],
    )

    assert export_request_digest(baseline) != export_request_digest(changed)
    assert build_export_request_snapshot(DictConfig(), ["onnx", "onnx"])[
        "formats"
    ] == ["onnx"]


def test_export_request_snapshot_normalizes_non_json_config_values(tmp_path):
    class DisplayValue:
        def __str__(self):
            return "display-value"

    snapshot = build_export_request_snapshot(
        DictConfig(
            {
                "optimization.imgsz": tmp_path / "size",
                "optimization.onnx_dynamic": {
                    "nested": (tmp_path / "dynamic", DisplayValue())
                },
            }
        ),
        ["onnx"],
    )

    settings = snapshot["settings"]["onnx"]
    assert settings["optimization.imgsz"] == os.fspath(tmp_path / "size")
    assert settings["optimization.onnx_dynamic"]["nested"] == [
        os.fspath(tmp_path / "dynamic"),
        "display-value",
    ]
    export_request_digest(snapshot)


def test_atomic_json_writer_replaces_complete_document(tmp_path):
    target = tmp_path / "cache.json"
    target.write_text('{"old": true}', encoding="utf-8")

    write_json_atomic(target, {"new": True})

    assert json.loads(target.read_text(encoding="utf-8")) == {"new": True}
    assert not list(tmp_path.glob(".cache.json.tmp-*"))


def test_atomic_json_writer_cleans_temporary_file_on_replace_failure(
    tmp_path,
    monkeypatch,
):
    target = tmp_path / "cache.json"
    target.write_text('{"old": true}', encoding="utf-8")
    monkeypatch.setattr(
        "yolov8.deployment.export_cache.os.replace",
        lambda *_args: (_ for _ in ()).throw(OSError("replace failed")),
    )

    with pytest.raises(OSError, match="replace failed"):
        write_json_atomic(target, {"new": True})

    assert json.loads(target.read_text(encoding="utf-8")) == {"old": True}
    assert not list(tmp_path.glob(".cache.json.tmp-*"))


@pytest.mark.parametrize("kind", ["missing", "empty_file", "empty_directory"])
def test_artifact_integrity_rejects_non_artifacts(tmp_path, kind):
    artifact = tmp_path / "artifact"
    if kind == "empty_file":
        artifact.touch()
    elif kind == "empty_directory":
        artifact.mkdir()

    with pytest.raises(ValueError):
        build_artifact_integrity(artifact)


def test_integrity_verification_reports_malformed_metadata(tmp_path):
    artifact = tmp_path / "model.onnx"
    artifact.write_bytes(b"onnx")

    valid, reason = verify_artifact_integrity(artifact, None)

    assert valid is False
    assert "malformed" in reason


def test_deployer_invalidates_tampered_and_config_changed_cache(tmp_path):
    from yolov8.deployment.deployer import UnifiedEdgeDeployer

    source = tmp_path / "model.pt"
    source.write_bytes(b"weights")
    artifact = tmp_path / "model.onnx"
    artifact.write_bytes(b"onnx-v1")
    baseline_config = DictConfig({"optimization.imgsz": 640})
    metadata = _metadata(source, artifact, baseline_config)
    deployer = object.__new__(UnifiedEdgeDeployer)
    deployer.logger = Logger()
    deployer.config = baseline_config
    deployer.config_manager = baseline_config

    assert (
        deployer._resolve_cached_export(metadata, ["onnx"], str(source))
        == str(artifact)
    )

    artifact.write_bytes(b"onnx-v2")
    assert deployer._resolve_cached_export(metadata, ["onnx"], str(source)) is None
    assert any("Invalidating cached onnx export" in item for item in deployer.logger.warnings)

    artifact.write_bytes(b"onnx-v1")
    deployer.config = DictConfig({"optimization.imgsz": 960})
    deployer.config_manager = deployer.config
    assert deployer._resolve_cached_export(metadata, ["onnx"], str(source)) is None
    assert any("current export settings" in item for item in deployer.logger.warnings)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda metadata: metadata.update(schema_version=2),
        lambda metadata: metadata.update(model_hash="wrong"),
        lambda metadata: metadata.update(formats=[["onnx"]]),
        lambda metadata: metadata.pop("artifact_integrity"),
    ],
)
def test_deployer_rejects_unverifiable_cache_metadata(tmp_path, mutation):
    from yolov8.deployment.deployer import UnifiedEdgeDeployer

    source = tmp_path / "model.pt"
    source.write_bytes(b"weights")
    artifact = tmp_path / "model.onnx"
    artifact.write_bytes(b"onnx")
    config = DictConfig()
    metadata = _metadata(source, artifact, config)
    mutation(metadata)
    deployer = object.__new__(UnifiedEdgeDeployer)
    deployer.logger = Logger()
    deployer.config = config
    deployer.config_manager = config

    assert deployer._resolve_cached_export(metadata, ["onnx"], str(source)) is None


def test_deployer_cache_handles_missing_artifact_and_hash_io_failure(
    tmp_path,
    monkeypatch,
):
    from yolov8.deployment.deployer import UnifiedEdgeDeployer

    source = tmp_path / "model.pt"
    source.write_bytes(b"weights")
    artifact = tmp_path / "model.onnx"
    artifact.write_bytes(b"onnx")
    config = DictConfig()
    metadata = _metadata(source, artifact, config)
    deployer = object.__new__(UnifiedEdgeDeployer)
    deployer.logger = Logger()
    deployer.config = config
    deployer.config_manager = config
    artifact.unlink()

    assert deployer._resolve_cached_export(metadata, ["onnx"], str(source)) is None
    assert any("missing artifact" in item for item in deployer.logger.warnings)

    artifact.write_bytes(b"onnx")
    monkeypatch.setattr(
        deployer,
        "_get_model_hash",
        lambda *_args: (_ for _ in ()).throw(OSError("read failed")),
    )
    assert deployer._resolve_cached_export(metadata, ["onnx"], str(source)) is None
    assert any("Unable to hash" in item for item in deployer.logger.warnings)


def test_deployer_cache_handles_tensorrt_compatibility_check_failure(
    tmp_path,
    monkeypatch,
):
    from yolov8.deployment import deployer as module

    source = tmp_path / "model.pt"
    source.write_bytes(b"weights")
    artifact = tmp_path / "model.engine"
    artifact.write_bytes(b"engine")
    config = DictConfig()
    request = build_export_request_snapshot(config, ["tensorrt"])
    metadata = {
        "schema_version": EXPORT_CACHE_SCHEMA_VERSION,
        "model_hash": hashlib.sha256(source.read_bytes()).hexdigest(),
        "formats": ["tensorrt"],
        "artifacts": {"tensorrt": str(artifact)},
        "artifact_integrity": {
            "tensorrt": build_artifact_integrity(artifact),
        },
        "export_request": request,
        "export_request_sha256": export_request_digest(request),
        "runtime_fingerprints": [],
    }
    deployer = object.__new__(module.UnifiedEdgeDeployer)
    deployer.logger = Logger()
    deployer.config = config
    deployer.config_manager = config
    monkeypatch.setattr(
        module,
        "evaluate_cached_tensorrt_engine",
        lambda *_args: (_ for _ in ()).throw(RuntimeError("probe failed")),
    )

    assert (
        deployer._resolve_cached_export(
            metadata,
            ["tensorrt"],
            str(source),
        )
        is None
    )
    assert any(
        "compatibility check failed" in item for item in deployer.logger.warnings
    )
