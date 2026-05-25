from __future__ import annotations

from pathlib import Path

import yaml

from yolov8.utils.dataset_registry import (
    list_dataset_registry,
    register_dataset,
    resolve_active_dataset_config,
    set_active_dataset,
    validate_dataset_config,
)


class _Config:
    def __init__(self, registry_path: str):
        self.values = {"data.registry_path": registry_path}
        self.saved = False

    def get(self, key, default=None):
        return self.values.get(key, default)

    def set(self, key, value):
        self.values[key] = value

    def save(self):
        self.saved = True


def _write_yolo_dataset(root: Path) -> Path:
    (root / "images" / "train").mkdir(parents=True)
    (root / "images" / "val").mkdir(parents=True)
    yaml_path = root / "data.yaml"
    yaml_path.write_text(
        yaml.safe_dump(
            {
                "path": ".",
                "train": "images/train",
                "val": "images/val",
                "nc": 2,
                "names": ["person", "helmet"],
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return yaml_path


def test_dataset_registry_registers_any_yolo_data_yaml(tmp_path):
    dataset_yaml = _write_yolo_dataset(tmp_path / "factory")
    config = _Config("registry.yaml")

    result = validate_dataset_config(dataset_yaml, project_root=tmp_path)
    record = register_dataset(
        name="factory",
        data_config=dataset_yaml,
        task_type="detect",
        config=config,
        project_root=tmp_path,
        set_active=True,
    )

    assert result.usable is True
    assert record.valid is True
    assert record.class_count == 2
    assert config.saved is True
    assert config.values["paths.data_config"] == "factory/data.yaml"
    assert config.values["training.data_config"] == "factory/data.yaml"
    assert config.values["data.dataset_path"] == "factory/data.yaml"
    assert resolve_active_dataset_config(config=config, project_root=tmp_path) == "factory/data.yaml"
    assert list_dataset_registry(config=config, project_root=tmp_path)[0].name == "factory"


def test_dataset_registry_keeps_broken_dataset_non_active(tmp_path):
    broken_yaml = tmp_path / "broken.yaml"
    broken_yaml.write_text("path: .\ntrain: images/train\nval: images/val\nnames: [car]\n", encoding="utf-8")
    config = _Config("registry.yaml")

    record = register_dataset(
        name="broken",
        data_config=broken_yaml,
        config=config,
        project_root=tmp_path,
        set_active=True,
    )

    assert record.valid is False
    assert "paths.data_config" not in config.values
    assert resolve_active_dataset_config(config=config, project_root=tmp_path) == ""


def test_set_active_dataset_accepts_absolute_paths(tmp_path):
    dataset_yaml = _write_yolo_dataset(tmp_path / "external")
    config = _Config("registry.yaml")

    stored = set_active_dataset(dataset_yaml.resolve(), name="external", config=config, project_root=tmp_path)

    assert stored == "external/data.yaml"
    assert config.values["data.active_dataset"] == "external"
