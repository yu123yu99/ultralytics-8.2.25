from pathlib import Path

import pytest
import yaml

from yolov8.utils.training_dataset_guard import (
    TrainingDatasetGuardError,
    enforce_training_dataset_guard,
    evaluate_training_dataset,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_FILES = (
    "config.yaml",
    "config.example.yaml",
    "config.yaml.stable",
    "yolov8/config.yaml",
    "yolov8/config/default_config.yaml",
)


def _guard_config(**overrides):
    guard = {
        "enabled": True,
        "smoke_markers": ["smoke"],
        "industrial_markers": ["industrial_defect"],
        "max_smoke_epochs": 5,
        "require_manifest": True,
        "manifest_filename": "manifest.yaml",
        "minimum_total_images": 3,
        "minimum_split_images": {"train": 1, "val": 1, "test": 1},
        "minimum_images_per_class": 1,
        "maximum_label_errors": 0,
    }
    guard.update(overrides)
    return {"training": {"dataset_guard": guard}}


def _create_formal_dataset(root: Path) -> Path:
    for class_id, split in enumerate(("train", "val", "test")):
        image_dir = root / "images" / split
        label_dir = root / "labels" / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        (image_dir / f"sample_{class_id}.png").write_bytes(b"image")
        (label_dir / f"sample_{class_id}.txt").write_text(
            f"{class_id} 0.5 0.5 0.2 0.2\n",
            encoding="utf-8",
        )
    (root / "manifest.yaml").write_text("dataset_name: formal\n", encoding="utf-8")
    data_yaml = root / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "nc": 3,
                "names": {0: "scratch", 1: "crack", 2: "bent"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return data_yaml


def test_smoke_dataset_is_limited_to_configured_epochs():
    config = _guard_config()

    allowed = evaluate_training_dataset(
        "datasets/industrial_defect_mvtec_smoke/data.yaml",
        5,
        config,
    )
    blocked = evaluate_training_dataset(
        "datasets/industrial_defect_mvtec_smoke/data.yaml",
        6,
        config,
    )

    assert allowed.allowed is True
    assert allowed.applicable is True
    assert blocked.allowed is False
    assert "最多允许训练 5 轮" in blocked.summary


def test_formal_industrial_dataset_passes_configured_readiness_gate(tmp_path: Path):
    data_yaml = _create_formal_dataset(tmp_path / "industrial_defect_v1")

    result = enforce_training_dataset_guard(data_yaml, 30, _guard_config())

    assert result.allowed is True
    assert result.total_images == 3
    assert result.split_counts == {"train": 1, "val": 1, "test": 1}
    assert result.class_image_counts == {0: 1, 1: 1, 2: 1}
    assert result.label_errors == 0


def test_formal_industrial_dataset_rejects_missing_class_coverage(tmp_path: Path):
    data_yaml = _create_formal_dataset(tmp_path / "industrial_defect_v1")
    (data_yaml.parent / "labels/test/sample_2.txt").write_text(
        "1 0.5 0.5 0.2 0.2\n",
        encoding="utf-8",
    )

    try:
        enforce_training_dataset_guard(data_yaml, 30, _guard_config())
    except TrainingDatasetGuardError as exc:
        message = str(exc)
    else:
        raise AssertionError("formal dataset readiness gate should reject missing class coverage")

    assert "类别 2 图像数 0" in message


def test_unrelated_dataset_is_not_scanned(tmp_path: Path):
    missing_yaml = tmp_path / "traffic_signs.yaml"

    result = evaluate_training_dataset(missing_yaml, 100, _guard_config())

    assert result.allowed is True
    assert result.applicable is False


def test_manifest_identity_prevents_path_rename_bypass(tmp_path: Path):
    data_yaml = _create_formal_dataset(tmp_path / "renamed_dataset")
    (data_yaml.parent / "manifest.yaml").write_text(
        "dataset_name: industrial_defect_v1\n",
        encoding="utf-8",
    )
    (data_yaml.parent / "labels/test/sample_2.txt").write_text(
        "1 0.5 0.5 0.2 0.2\n",
        encoding="utf-8",
    )

    result = evaluate_training_dataset(data_yaml, 30, _guard_config())

    assert result.applicable is True
    assert result.allowed is False
    assert "类别 2 图像数 0" in result.summary


@pytest.mark.parametrize("epochs", [True, -1, 1.5, "invalid"])
def test_guard_rejects_non_integer_or_negative_epochs(epochs) -> None:
    with pytest.raises(ValueError, match="非负整数"):
        evaluate_training_dataset(
            "datasets/industrial_defect_mvtec_smoke/data.yaml",
            epochs,
            _guard_config(),
        )


def test_guard_uses_configured_epochs_when_call_omits_override() -> None:
    config = _guard_config()
    config["training"]["epochs"] = 6

    result = evaluate_training_dataset(
        "datasets/industrial_defect_mvtec_smoke/data.yaml",
        None,
        config,
    )

    assert result.allowed is False
    assert "最多允许训练 5 轮" in result.summary


def test_training_dataset_guard_defaults_are_synchronized() -> None:
    guards = []
    for relative_path in DEFAULT_CONFIG_FILES:
        payload = yaml.safe_load(
            (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
        )
        guards.append(payload["training"]["dataset_guard"])

    assert all(guard == guards[0] for guard in guards[1:])
    assert guards[0]["enabled"] is True
