import json
from pathlib import Path
import py_compile

import yaml


class Logger:
    def info(self, *_args, **_kwargs):
        return None

    def warning(self, *_args, **_kwargs):
        return None

    def error(self, *_args, **_kwargs):
        return None


def _config(tmp_path: Path):
    return {
        "deployment": {
            "package_dir": str(tmp_path / "packages"),
            "verify_runner_timeout_sec": 5.0,
            "inference": {
                "source": "",
                "conf": 0.37,
                "iou": 0.42,
                "imgsz": 320,
                "device": "cpu",
                "save": False,
                "show": False,
                "project": "runs/deploy",
                "run_name": "integrity",
                "max_frames": 0,
            },
            "package_build": {
                "lock_filename": ".package.lock",
                "lock_timeout_ms": 5000,
                "lock_poll_ms": 10,
                "filesystem_retry_attempts": 2,
                "filesystem_retry_delay_seconds": 0.0,
            },
        },
        "api": {"bootstrap_key": "must-not-be-packaged"},
    }


def test_packager_writes_minimal_config_manifest_and_detects_tampering(tmp_path):
    from yolov8.deployment.packaging_utils import DeploymentPackager

    model = tmp_path / "model.onnx"
    model.write_bytes(b"onnx-model")
    packager = DeploymentPackager(_config(tmp_path), Logger())

    package = Path(
        packager.create_package(
            str(model),
            package_name="integrity",
            include_dependencies=False,
        )
    )
    config_payload = yaml.safe_load(
        (package / "configs" / "config.yaml").read_text(encoding="utf-8")
    )
    manifest = json.loads(
        (package / "manifest.sha256.json").read_text(encoding="utf-8")
    )

    assert set(config_payload) == {"deployment"}
    assert set(config_payload["deployment"]) == {
        "inference",
        "verify_runner_timeout_sec",
    }
    assert config_payload["deployment"]["inference"]["conf"] == 0.37
    assert "api" not in config_payload
    assert "models/model.onnx" in manifest["files"]
    assert packager.validate_package(package, require_manifest=True)["valid"] is True
    py_compile.compile(
        str(package / "scripts" / "verify_deployment.py"),
        doraise=True,
    )

    (package / "models" / "model.onnx").write_bytes(b"tampered!!")
    tampered = packager.validate_package(package, require_manifest=True)
    assert tampered["valid"] is False
    assert any(
        "Manifest" in issue
        for issue in tampered["critical_issues"]
    )


def test_packager_manifest_detects_unmanaged_files_and_invalid_structure(tmp_path):
    from yolov8.deployment.packaging_utils import DeploymentPackager

    model = tmp_path / "model.pt"
    model.write_bytes(b"model")
    packager = DeploymentPackager(_config(tmp_path), Logger())
    package = Path(
        packager.create_package(
            str(model),
            package_name="unmanaged",
            include_dependencies=False,
        )
    )
    (package / "unexpected.txt").write_text("extra", encoding="utf-8")

    unmanaged = packager.validate_package(package, require_manifest=True)
    assert unmanaged["valid"] is False
    assert "Unmanaged package file: unexpected.txt" in unmanaged["critical_issues"]

    broken = tmp_path / "broken"
    broken.mkdir()
    for name in ("models", "scripts", "configs"):
        (broken / name).write_text("not a directory", encoding="utf-8")
    validation = packager.validate_package(broken)
    assert validation["valid"] is False
    assert set(validation["critical_issues"]) >= {
        "Missing directory: models",
        "Missing directory: scripts",
        "Missing directory: configs",
    }
