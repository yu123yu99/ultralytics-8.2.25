from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import zipfile

import pytest

from yolov8.gui.widgets import deploy_runtime
from yolov8.gui.widgets.deploy_subprocess_protocol import (
    DEPLOY_PROTOCOL_SCHEMA_VERSION,
    DeploySubprocessSettings,
    encode_deploy_protocol_line,
    parse_deploy_protocol_line,
)


def _publication(
    root: Path,
    *,
    package_name: str = "edge_package",
    compress: bool = False,
) -> deploy_runtime.DeploymentPublicationSettings:
    return deploy_runtime.DeploymentPublicationSettings(
        destination_root=root,
        package_name=package_name,
        compress=compress,
        lock_filename=".package.lock",
        lock_timeout_ms=1000,
        lock_poll_ms=10,
        filesystem_retry_attempts=1,
        filesystem_retry_delay_seconds=0,
    )


def _write_package(path: Path, marker: bytes) -> Path:
    for name in ("models", "scripts", "configs"):
        (path / name).mkdir(parents=True, exist_ok=True)
    (path / "models" / "model.onnx").write_bytes(marker)
    (path / "scripts" / "run_deployment.py").write_text("", encoding="utf-8")
    (path / "scripts" / "verify_deployment.py").write_text("", encoding="utf-8")
    (path / "configs" / "config.yaml").write_text("deployment: {}\n", encoding="utf-8")
    return path


def _write_archive(path: Path, marker: bytes) -> Path:
    with zipfile.ZipFile(path, "w") as stream:
        stream.writestr("edge_package/models/model.onnx", marker)
    return path


def test_deploy_protocol_and_settings_are_strict() -> None:
    line = encode_deploy_protocol_line("result", {"staged_package_dir": "package"})
    message = parse_deploy_protocol_line(line)

    assert message is not None
    assert message.kind == "result"
    assert message.payload["staged_package_dir"] == "package"
    assert parse_deploy_protocol_line("normal log") is None
    with pytest.raises(ValueError, match="invalid result"):
        parse_deploy_protocol_line("__YOLOV8_DEPLOY_RESULT__|{")

    values = {
        "gui.defaults.deploy_page.process_poll_interval_ms": 25,
        "gui.defaults.deploy_page.process_terminate_timeout_ms": 500,
        "gui.defaults.deploy_page.subprocess_output_max_chars": 1000,
        "gui.defaults.deploy_page.staging_dir_name": ".stage",
    }
    config = SimpleNamespace(get=lambda key, default=None: values.get(key, default))
    settings = DeploySubprocessSettings.from_config(config)
    assert settings.poll_interval_seconds == 0.025
    assert settings.terminate_timeout_seconds == 0.5
    values.pop("gui.defaults.deploy_page.staging_dir_name")
    with pytest.raises(KeyError, match="staging_dir_name"):
        DeploySubprocessSettings.from_config(config)


def test_snapshot_is_private_and_forwards_fp16_to_optimizer(tmp_path) -> None:
    original = {
        "deployment": {
            "target_platform": "old",
            "optimization": {"onnx": False, "tensorrt": False, "fp16": False},
        },
        "optimization": {"fp16": False},
        "paths": {"output": "runs"},
    }
    before = deepcopy(original)
    request_dir = tmp_path / "request"
    request_dir.mkdir()

    snapshot = deploy_runtime.build_deployment_config_snapshot(
        original,
        request_dir,
        _publication(tmp_path / "deliveries", compress=True),
        platform="jetson",
        use_onnx=True,
        use_trt=True,
        use_fp16=True,
    )

    assert original == before
    assert snapshot["deployment"]["target_platform"] == "jetson"
    assert snapshot["deployment"]["optimization"] == {
        "onnx": True,
        "tensorrt": True,
        "fp16": True,
    }
    assert snapshot["optimization"]["fp16"] is True
    assert Path(snapshot["deployment"]["package_dir"]).is_relative_to(request_dir)
    assert Path(snapshot["paths"]["output"]).is_relative_to(request_dir)


def test_request_payload_validation(tmp_path) -> None:
    model = tmp_path / "model.pt"
    model.write_bytes(b"weights")
    request_dir = tmp_path / "request"
    request_dir.mkdir()
    config_path = request_dir / "deployment-config.yaml"
    config_path.write_text("deployment: {}\n", encoding="utf-8")
    request = deploy_runtime.DeploymentJobRequest(
        model_path=model.resolve(),
        request_dir=request_dir.resolve(),
        config_path=config_path.resolve(),
        run_benchmark=True,
        validate_after_deploy=False,
        package_name="edge_package",
        compress=False,
    )

    restored = deploy_runtime.DeploymentJobRequest.from_payload(request.to_payload())
    assert restored == request
    payload = request.to_payload()
    payload["schema_version"] = DEPLOY_PROTOCOL_SCHEMA_VERSION + 1
    with pytest.raises(ValueError, match="schema version"):
        deploy_runtime.DeploymentJobRequest.from_payload(payload)


def test_execute_deployment_uses_staged_model_and_forwards_benchmark(
    monkeypatch,
    tmp_path,
) -> None:
    from yolov8.deployment import deployer as deployer_module

    model = tmp_path / "model.pt"
    model.write_bytes(b"weights")
    request_dir = tmp_path / "request"
    request_dir.mkdir()
    config_path = request_dir / "deployment-config.yaml"
    config_path.write_text("deployment: {}\n", encoding="utf-8")
    calls = []

    class FakeDeployer:
        def __init__(self, config_path, auto_detect, validate_config):
            self.config_manager = SimpleNamespace(get=lambda _key, default=None: default)
            calls.append((config_path, auto_detect, validate_config))

        def deploy(self, model_path=None, run_benchmark=False):
            staged_model = Path(model_path)
            calls.append((staged_model, run_benchmark))
            package = _write_package(
                request_dir / "packages" / "edge_package",
                staged_model.read_bytes(),
            )
            return {"status": "success", "artifact_path": str(package)}

    monkeypatch.setattr(deployer_module, "UnifiedEdgeDeployer", FakeDeployer)
    request = deploy_runtime.DeploymentJobRequest(
        model_path=model.resolve(),
        request_dir=request_dir.resolve(),
        config_path=config_path.resolve(),
        run_benchmark=True,
        validate_after_deploy=False,
        package_name="edge_package",
        compress=False,
    )

    artifacts = deploy_runtime.execute_staged_deployment(request)

    staged_model, run_benchmark = calls[1]
    assert staged_model != model
    assert staged_model.is_relative_to(request_dir)
    assert staged_model.read_bytes() == b"weights"
    assert run_benchmark is True
    assert artifacts.package_dir == request_dir / "packages" / "edge_package"
    assert artifacts.size_bytes > 0


def test_publication_replaces_directory_and_zip_as_one_unit(tmp_path) -> None:
    root = tmp_path / "deliveries"
    old_package = _write_package(root / "edge_package", b"old")
    old_archive = _write_archive(root / "edge_package.zip", b"old")
    staged_package = _write_package(tmp_path / "stage" / "edge_package", b"new")
    staged_archive = _write_archive(tmp_path / "stage" / "edge_package.zip", b"new")

    published = deploy_runtime.publish_deployment_artifacts(
        staged_package,
        staged_archive,
        _publication(root, compress=True),
    )

    assert published == old_archive.resolve()
    assert (old_package / "models" / "model.onnx").read_bytes() == b"new"
    with zipfile.ZipFile(old_archive) as stream:
        assert stream.read("edge_package/models/model.onnx") == b"new"
    assert not list(root.glob(".*.deploy-backup-*"))


def test_publication_rolls_back_both_artifacts_when_archive_move_fails(
    monkeypatch,
    tmp_path,
) -> None:
    root = tmp_path / "deliveries"
    old_package = _write_package(root / "edge_package", b"old")
    old_archive = _write_archive(root / "edge_package.zip", b"old")
    staged_package = _write_package(tmp_path / "stage" / "edge_package", b"new")
    staged_archive = _write_archive(tmp_path / "stage" / "edge_package.zip", b"new")
    real_replace = deploy_runtime.os.replace

    def fail_archive_publish(source, target):
        if Path(source) == staged_archive.resolve() and Path(target) == old_archive.resolve():
            raise OSError("archive publish failed")
        return real_replace(source, target)

    monkeypatch.setattr(deploy_runtime.os, "replace", fail_archive_publish)

    with pytest.raises(OSError, match="archive publish failed"):
        deploy_runtime.publish_deployment_artifacts(
            staged_package,
            staged_archive,
            _publication(root, compress=True),
        )

    assert (old_package / "models" / "model.onnx").read_bytes() == b"old"
    with zipfile.ZipFile(old_archive) as stream:
        assert stream.read("edge_package/models/model.onnx") == b"old"
    assert not list(root.glob(".*.deploy-backup-*"))


def test_uncompressed_publication_removes_stale_archive(tmp_path) -> None:
    root = tmp_path / "deliveries"
    _write_package(root / "edge_package", b"old")
    stale_archive = _write_archive(root / "edge_package.zip", b"old")
    staged_package = _write_package(tmp_path / "stage" / "edge_package", b"new")

    published = deploy_runtime.publish_deployment_artifacts(
        staged_package,
        None,
        _publication(root, compress=False),
    )

    assert published == (root / "edge_package").resolve()
    assert not stale_archive.exists()
