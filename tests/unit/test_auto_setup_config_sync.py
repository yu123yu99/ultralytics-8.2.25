from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILES = (
    "config.yaml",
    "config.example.yaml",
    "config.yaml.stable",
    "yolov8/config.yaml",
    "yolov8/config/default_config.yaml",
)


def test_auto_setup_configuration_is_synchronized() -> None:
    sections = []
    for relative_path in CONFIG_FILES:
        payload = yaml.safe_load((PROJECT_ROOT / relative_path).read_text(encoding="utf-8"))
        sections.append(payload["auto_setup"])

    assert all(section == sections[0] for section in sections[1:])
    assert sections[0]["requirements_file"] == "yolov8/requirements.txt"
    assert sections[0]["check_optional_deps"] is False
    assert sections[0]["check_edge_optional_deps"] is False
