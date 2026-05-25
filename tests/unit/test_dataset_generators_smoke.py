from __future__ import annotations


def test_shape_dataset_generator_creates_minimal_yolo_dataset(monkeypatch, tmp_path):
    from scripts.generate_shape_dataset import generate_v3_professional

    for name in ("FACTORY_OUTPUT_DIR", "FACTORY_NUM_IMAGES", "FACTORY_VAL_RATIO", "FACTORY_BG_DIR"):
        monkeypatch.delenv(name, raising=False)

    out_dir = tmp_path / "shape"
    generate_v3_professional(output_dir=str(out_dir), num_images=1, img_size=128)

    assert (out_dir / "data.yaml").is_file()
    assert (out_dir / "train" / "images" / "img_0.jpg").is_file()
    assert (out_dir / "train" / "labels" / "img_0.txt").is_file()


def test_traffic_sign_dataset_generator_creates_minimal_yolo_dataset(monkeypatch, tmp_path):
    from scripts.generate_traffic_sign_dataset import generate_traffic_sign_dataset

    for name in ("FACTORY_OUTPUT_DIR", "FACTORY_NUM_IMAGES", "FACTORY_VAL_RATIO", "FACTORY_BG_DIR"):
        monkeypatch.delenv(name, raising=False)

    out_dir = tmp_path / "traffic_signs"
    generate_traffic_sign_dataset(output_dir=str(out_dir), num_images=1, img_size=128)

    assert (out_dir / "data.yaml").is_file()
    assert (out_dir / "train" / "images" / "img_00000.jpg").is_file()
    assert (out_dir / "train" / "labels" / "img_00000.txt").is_file()
