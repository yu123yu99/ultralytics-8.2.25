import cv2
import numpy as np

from yolov8.data import dataset_augmenter as augmenter_module
from yolov8.data.dataset_augmenter import DatasetAugmenter
from yolov8.utils.data import augmentation_pipeline


def test_dataset_augmenter_flips_yolo_labels_with_images(tmp_path, monkeypatch):
    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    out_images_dir = tmp_path / "out_images"
    out_labels_dir = tmp_path / "out_labels"
    images_dir.mkdir()
    labels_dir.mkdir()

    frame = np.zeros((8, 10, 3), dtype=np.uint8)
    frame[:, :5] = (255, 0, 0)
    frame[:, 5:] = (0, 255, 0)
    assert cv2.imwrite(str(images_dir / "sample.jpg"), frame)
    (labels_dir / "sample.txt").write_text("0 0.250000 0.500000 0.200000 0.300000\n", encoding="utf-8")

    monkeypatch.setattr(augmentation_pipeline.random, "random", lambda: 0.0)
    monkeypatch.setattr(augmenter_module.random, "random", lambda: 0.0)

    augmenter = DatasetAugmenter(
        str(images_dir),
        str(labels_dir),
        output_images_dir=str(out_images_dir),
        output_labels_dir=str(out_labels_dir),
        augmentation_config={"strategies": ["flip"]},
    )

    result = augmenter.augment_dataset(num_augmentations_per_image=1, copy_original=False)

    assert result["augmented_images"] == 1
    label_parts = (out_labels_dir / "sample_aug0.txt").read_text(encoding="utf-8").split()
    assert label_parts == ["0", "0.750000", "0.500000", "0.200000", "0.300000"]


def test_dataset_augmenter_processes_bmp_images_like_gui_worker(tmp_path):
    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    out_images_dir = tmp_path / "out_images"
    out_labels_dir = tmp_path / "out_labels"
    images_dir.mkdir()
    labels_dir.mkdir()

    frame = np.full((8, 10, 3), 127, dtype=np.uint8)
    assert cv2.imwrite(str(images_dir / "sample.bmp"), frame)
    (labels_dir / "sample.txt").write_text("0 0.500000 0.500000 0.200000 0.300000\n", encoding="utf-8")

    augmenter = DatasetAugmenter(
        str(images_dir),
        str(labels_dir),
        output_images_dir=str(out_images_dir),
        output_labels_dir=str(out_labels_dir),
        augmentation_config={"strategies": []},
    )

    result = augmenter.augment_dataset(num_augmentations_per_image=1, copy_original=False)

    assert result["total_images"] == 1
    assert result["augmented_images"] == 1
    assert (out_images_dir / "sample_aug0.bmp").is_file()
    assert (out_labels_dir / "sample_aug0.txt").read_text(encoding="utf-8").split() == [
        "0",
        "0.500000",
        "0.500000",
        "0.200000",
        "0.300000",
    ]
