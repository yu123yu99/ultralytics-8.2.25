from pathlib import Path

import pytest
import yaml

from yolov8.deployment.packaging_config import (
    DeploymentInferenceConfig,
    PackageBuildConfig,
    resolve_deployment_inference_config,
    resolve_package_build_config,
)


CONFIG_PATHS = (
    Path("config.yaml"),
    Path("config.example.yaml"),
    Path("config.yaml.stable"),
    Path("yolov8/config.yaml"),
    Path("yolov8/config/default_config.yaml"),
)


def _config(tmp_path: Path):
    return {
        "deployment": {
            "package_dir": str(tmp_path / "packages"),
            "verify_runner_timeout_sec": 12.5,
            "package_build": {
                "lock_filename": ".build.lock",
                "lock_timeout_ms": 1000,
                "lock_poll_ms": 25,
                "filesystem_retry_attempts": 3,
                "filesystem_retry_delay_seconds": 0.2,
            },
            "inference": {
                "source": "",
                "conf": 0.2,
                "iou": 0.5,
                "imgsz": 320,
                "device": "cpu",
                "save": False,
                "show": False,
                "project": "runs/deploy",
                "run_name": "predict",
                "max_frames": 0,
            },
        }
    }


def test_packaging_config_resolves_nested_values(tmp_path):
    config = _config(tmp_path)

    assert resolve_package_build_config(config) == PackageBuildConfig(
        package_dir=tmp_path / "packages",
        lock_filename=".build.lock",
        lock_timeout_ms=1000,
        lock_poll_ms=25,
        filesystem_retry_attempts=3,
        filesystem_retry_delay_seconds=0.2,
        verify_runner_timeout_sec=12.5,
    )
    inference = resolve_deployment_inference_config(config)
    assert inference == DeploymentInferenceConfig(
        source="",
        conf=0.2,
        iou=0.5,
        imgsz=320,
        device="cpu",
        save=False,
        show=False,
        project="runs/deploy",
        run_name="predict",
        max_frames=0,
    )
    assert inference.to_dict()["imgsz"] == 320


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("deployment", "package_build", "lock_timeout_ms"), True),
        (("deployment", "package_build", "lock_poll_ms"), 0),
        (("deployment", "package_build", "filesystem_retry_attempts"), 1.5),
        (
            ("deployment", "package_build", "filesystem_retry_delay_seconds"),
            float("nan"),
        ),
        (("deployment", "verify_runner_timeout_sec"), float("inf")),
        (("deployment", "package_build", "lock_filename"), "../unsafe.lock"),
    ],
)
def test_package_build_config_rejects_invalid_values(tmp_path, path, value):
    config = _config(tmp_path)
    current = config
    for part in path[:-1]:
        current = current[part]
    current[path[-1]] = value

    with pytest.raises((ValueError, NotADirectoryError)):
        resolve_package_build_config(config)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("conf", True),
        ("iou", float("nan")),
        ("imgsz", True),
        ("imgsz", 0),
        ("device", ""),
        ("save", 1),
        ("show", "false"),
        ("project", ""),
        ("run_name", ""),
        ("max_frames", -1),
        ("max_frames", 1.5),
    ],
)
def test_inference_config_rejects_invalid_values(tmp_path, key, value):
    config = _config(tmp_path)
    config["deployment"]["inference"][key] = value

    with pytest.raises(ValueError):
        resolve_deployment_inference_config(config)


def test_packaging_settings_match_across_project_configs():
    builds = []
    inference = []
    for path in CONFIG_PATHS:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        builds.append(resolve_package_build_config(payload))
        inference.append(resolve_deployment_inference_config(payload))

    assert all(item == builds[0] for item in builds[1:])
    assert all(item == inference[0] for item in inference[1:])
