from pathlib import Path

from yolov8.utils.training_cache_policy import analyze_disk_cache_policy


def _write_dataset_yaml(root: Path) -> Path:
    yaml_path = root / "data.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                f"path: {root}",
                "train: images/train",
                "val: images/val",
                "names:",
                "  0: person",
            ]
        ),
        encoding="utf-8",
    )
    return yaml_path


def test_disk_cache_policy_falls_back_when_cache_not_ready(tmp_path):
    train_dir = tmp_path / "images" / "train"
    val_dir = tmp_path / "images" / "val"
    train_dir.mkdir(parents=True)
    val_dir.mkdir(parents=True)

    for idx in range(6):
        (train_dir / f"img_{idx}.jpg").write_bytes(b"jpg")
    for idx in range(2):
        (train_dir / f"img_{idx}.npy").write_bytes(b"npy")

    yaml_path = _write_dataset_yaml(tmp_path)
    policy = analyze_disk_cache_policy(
        "disk",
        yaml_path,
        min_ready_ratio=0.95,
        min_images_for_fallback=5,
    )

    assert policy.fallback_applied is True
    assert policy.effective_mode is False
    assert policy.image_count == 6
    assert policy.npy_count == 2
    assert "尚未建完" in policy.message


def test_disk_cache_policy_keeps_disk_when_cache_ready(tmp_path):
    train_dir = tmp_path / "images" / "train"
    val_dir = tmp_path / "images" / "val"
    train_dir.mkdir(parents=True)
    val_dir.mkdir(parents=True)

    for idx in range(4):
        (train_dir / f"img_{idx}.jpg").write_bytes(b"jpg")
        (train_dir / f"img_{idx}.npy").write_bytes(b"npy")

    yaml_path = _write_dataset_yaml(tmp_path)
    policy = analyze_disk_cache_policy(
        "disk",
        yaml_path,
        min_ready_ratio=0.95,
        min_images_for_fallback=3,
    )

    assert policy.fallback_applied is False
    assert policy.effective_mode == "disk"
    assert policy.image_count == 4
    assert policy.npy_count == 4
    assert "就绪" in policy.message
