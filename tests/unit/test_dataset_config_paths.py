from __future__ import annotations

from pathlib import Path

import yaml

from yolov8.utils.dataset_registry import resolve_dataset_registry_path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _resolve_yaml_path(yaml_file: Path, value: object) -> Path:
    path = Path(str(value))
    if path.is_absolute():
        return path
    return (yaml_file.parent / path).resolve()


def _assert_yolo_dataset_config_is_usable(yaml_file: Path) -> None:
    payload = yaml.safe_load(yaml_file.read_text(encoding="utf-8"))
    raw_root = payload.get("path")
    dataset_root = (
        _resolve_yaml_path(yaml_file, raw_root)
        if raw_root
        else yaml_file.parent.resolve()
    )
    assert dataset_root.is_dir()
    assert (dataset_root / str(payload["train"])).is_dir()
    assert (dataset_root / str(payload["val"])).is_dir()
    assert int(payload["nc"]) == len(payload["names"])


def test_dataset_config_without_path_uses_yaml_directory(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    (dataset_root / "images" / "train").mkdir(parents=True)
    (dataset_root / "images" / "val").mkdir(parents=True)
    yaml_file = dataset_root / "data.yaml"
    yaml_file.write_text(
        "train: images/train\n"
        "val: images/val\n"
        "nc: 1\n"
        "names:\n"
        "  0: defect\n",
        encoding="utf-8",
    )

    _assert_yolo_dataset_config_is_usable(yaml_file)


def test_project_config_dataset_yaml_paths_are_generic_or_usable() -> None:
    config = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    paths = [
        config["paths"].get("data_config", ""),
        config["training"].get("data_config", ""),
        config["data"].get("dataset_path", ""),
    ]

    for raw_path in paths:
        if not raw_path:
            continue
        yaml_file = PROJECT_ROOT / str(raw_path)
        assert yaml_file.is_file(), str(yaml_file)
        _assert_yolo_dataset_config_is_usable(yaml_file)

    registry_path = resolve_dataset_registry_path(project_root=PROJECT_ROOT, config=None)
    assert registry_path.is_file()


def test_default_intersection_builder_config_uses_available_enabled_sources() -> None:
    config_file = PROJECT_ROOT / "tools" / "traffic_intersection" / "intersection_dataset_config.yaml"
    payload = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    enabled_sources = [source for source in payload["sources"].values() if source.get("enabled", True)]

    assert enabled_sources
    for source in enabled_sources:
        root = PROJECT_ROOT / str(source["root"])
        assert root.is_dir(), str(root)
