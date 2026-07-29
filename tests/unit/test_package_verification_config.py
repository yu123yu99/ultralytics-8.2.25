from pathlib import Path

import pytest
import yaml

from yolov8.deployment.package_verification_config import (
    PackageVerificationConfig,
    resolve_package_verification_config,
)


CONFIG_PATHS = (
    Path("config.yaml"),
    Path("config.example.yaml"),
    Path("config.yaml.stable"),
    Path("yolov8/config.yaml"),
    Path("yolov8/config/default_config.yaml"),
)


def _config():
    return {
        "deployment": {
            "verify_process_timeout_sec": 3.0,
            "verify_terminate_timeout_sec": 0.25,
            "verification": {
                "max_archive_entries": 20,
                "max_archive_uncompressed_bytes": 4096,
            },
        }
    }


def test_package_verification_config_uses_global_defaults_when_missing():
    assert resolve_package_verification_config(None) == PackageVerificationConfig()
    assert resolve_package_verification_config({}) == PackageVerificationConfig()


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("deployment", "verify_process_timeout_sec"), True),
        (("deployment", "verify_process_timeout_sec"), "bad"),
        (("deployment", "verify_process_timeout_sec"), 0),
        (("deployment", "verify_terminate_timeout_sec"), float("nan")),
        (("deployment", "verification", "max_archive_entries"), True),
        (("deployment", "verification", "max_archive_entries"), 1.5),
        (("deployment", "verification", "max_archive_entries"), 0),
        (
            ("deployment", "verification", "max_archive_uncompressed_bytes"),
            "bad",
        ),
    ],
)
def test_package_verification_config_rejects_invalid_values(path, value):
    config = _config()
    current = config
    for part in path[:-1]:
        current = current[part]
    current[path[-1]] = value

    with pytest.raises(ValueError):
        resolve_package_verification_config(config)


def test_package_verification_settings_match_across_project_configs():
    settings = []
    for path in CONFIG_PATHS:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        settings.append(resolve_package_verification_config(payload))

    assert all(item == settings[0] for item in settings[1:])
    assert settings[0] == PackageVerificationConfig()
