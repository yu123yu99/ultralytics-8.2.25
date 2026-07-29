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
SYNCHRONIZED_SECTIONS = (
    "ab_testing",
    "advanced_ensemble",
    "asset_deduplicator",
    "auto_augmentation_selector",
    "auto_setup",
    "confusion_diagnoser",
    "data_miner",
    "detection_analytics",
    "experimental_coordination",
    "filesystem_persistence",
    "hard_example_mining",
    "label_cleaner",
    "multi_gpu_inference",
    "workflow_reporter",
)


def _load_config(relative_path: str) -> dict:
    return yaml.safe_load((PROJECT_ROOT / relative_path).read_text(encoding="utf-8")) or {}


def _flatten_leaves(value, prefix: str = "") -> dict[str, object]:
    if not isinstance(value, dict):
        return {prefix: value}

    flattened: dict[str, object] = {}
    for key, item in value.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        flattened.update(_flatten_leaves(item, path))
    return flattened


def test_auto_setup_configuration_is_synchronized() -> None:
    sections = [_load_config(relative_path)["auto_setup"] for relative_path in CONFIG_FILES]

    assert all(section == sections[0] for section in sections[1:])
    assert sections[0]["requirements_file"] == "yolov8/requirements.txt"
    assert sections[0]["check_optional_deps"] is False
    assert sections[0]["check_edge_optional_deps"] is False


def test_shared_feature_sections_are_synchronized() -> None:
    documents = [_load_config(relative_path) for relative_path in CONFIG_FILES]

    for section_name in SYNCHRONIZED_SECTIONS:
        sections = [document[section_name] for document in documents]
        assert all(section == sections[0] for section in sections[1:]), section_name


def test_example_overlapping_defaults_match_package_defaults() -> None:
    example = _flatten_leaves(_load_config("config.example.yaml"))
    package_defaults = _flatten_leaves(_load_config("yolov8/config/default_config.yaml"))
    shared_paths = sorted(example.keys() & package_defaults.keys())

    differences = {
        path: (example[path], package_defaults[path])
        for path in shared_paths
        if example[path] != package_defaults[path] or type(example[path]) is not type(package_defaults[path])
    }

    assert shared_paths
    assert differences == {}
