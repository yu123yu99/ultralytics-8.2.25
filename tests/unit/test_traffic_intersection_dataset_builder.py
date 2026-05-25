from pathlib import Path

import pytest

from tools.traffic_intersection.intersection_dataset_builder import _load_config, build_dataset


def _write_config(path: Path, *, dawn_root: str = "${TRAFFIC_DAWN_ROOT}") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"""
dataset_name: traffic_intersection_v1
output_root: datasets/traffic_intersection_v1
target_classes:
  - person
  - car
sources:
  bdd100k:
    enabled: true
    root: datasets/bdd100k
  dawn:
    enabled: false
    root: {dawn_root}
    train_ratio: 0.85
""".strip()
        + "\n",
        encoding="utf-8",
    )


def test_intersection_config_resolves_project_relative_paths(tmp_path, monkeypatch):
    config_path = tmp_path / "tools" / "traffic_intersection" / "intersection_dataset_config.yaml"
    _write_config(config_path)
    monkeypatch.setenv("TRAFFIC_DAWN_ROOT", str(tmp_path / "external" / "DAWN"))

    config = _load_config(config_path)

    assert config.output_root == tmp_path / "datasets" / "traffic_intersection_v1"
    assert config.sources["bdd100k"].root == tmp_path / "datasets" / "bdd100k"
    assert config.sources["dawn"].root == tmp_path / "external" / "DAWN"
    assert config.sources["dawn"].options["train_ratio"] == 0.85


def test_intersection_config_keeps_absolute_paths(tmp_path):
    config_path = tmp_path / "custom" / "intersection_dataset_config.yaml"
    absolute_root = tmp_path / "absolute" / "DAWN"
    _write_config(config_path, dawn_root=str(absolute_root))

    config = _load_config(config_path)

    assert config.output_root == tmp_path / "custom" / "datasets" / "traffic_intersection_v1"
    assert config.sources["dawn"].root == absolute_root


def test_intersection_build_fails_before_reset_when_enabled_source_is_missing(tmp_path):
    config_path = tmp_path / "tools" / "traffic_intersection" / "intersection_dataset_config.yaml"
    _write_config(config_path)
    output_images = tmp_path / "datasets" / "traffic_intersection_v1" / "images" / "train"
    output_images.mkdir(parents=True)
    sentinel = output_images / "keep.jpg"
    sentinel.write_text("existing output", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="bdd100k"):
        build_dataset(config_path)

    assert sentinel.exists()
