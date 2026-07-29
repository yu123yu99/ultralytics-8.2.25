from pathlib import Path

import yaml

from yolov8.utils.yolo_legacy_smoke import ensure_legacy_smoke_weights, prepare_legacy_smoke_dataset


def test_prepare_legacy_smoke_dataset_creates_minimal_detection_layout(tmp_path):
    (tmp_path / "data" / "samples").mkdir(parents=True)
    (tmp_path / "data" / "labels" / "auto_samples").mkdir(parents=True)
    (tmp_path / "yolov8").mkdir(parents=True)

    for name in ("bus.jpg", "zidane.jpg"):
        (tmp_path / "data" / "samples" / name).write_bytes(b"fake-image")
    for name in ("bus.txt", "zidane.txt"):
        (tmp_path / "data" / "labels" / "auto_samples" / name).write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")

    smoke_names = {index: f"class_{index}" for index in range(80)}
    (tmp_path / "yolov8" / "smoke_classes.yaml").write_text(
        yaml.safe_dump({"names": smoke_names}, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

    data_yaml = Path(prepare_legacy_smoke_dataset(tmp_path))
    payload = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))

    assert data_yaml.exists()
    assert "path" not in payload
    assert (data_yaml.parent / payload["train"]).exists()
    assert (data_yaml.parent / payload["val"]).exists()
    assert len(payload["names"]) == 80
    assert (data_yaml.parent / "images" / "train" / "bus.jpg").exists()
    assert (data_yaml.parent / "labels" / "val" / "zidane.txt").exists()


def test_ensure_legacy_smoke_weights_uses_family_mapping(tmp_path, monkeypatch):
    captured = {}

    def fake_download(url: str, target: Path, on_step=None):
        captured["url"] = url
        captured["target"] = target
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("fake-weight", encoding="utf-8")
        return str(target)

    monkeypatch.setattr("yolov8.utils.yolo_legacy_smoke._download_file", fake_download)

    case, weight_path = ensure_legacy_smoke_weights("yolov9", project_root=tmp_path)

    assert case.display_name == "YOLOv9"
    assert case.weights_name == "gelan-s.pt"
    assert captured["url"].endswith("/gelan-s.pt")
    assert Path(weight_path).name == "gelan-s.pt"
