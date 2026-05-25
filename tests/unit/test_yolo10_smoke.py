from pathlib import Path

import yaml

from yolov8.utils.yolo10_smoke import (
    ensure_yolo10_smoke_weights,
    prepare_yolo10_smoke_datasets,
)


def test_prepare_yolo10_smoke_datasets_creates_detect_layout(tmp_path):
    (tmp_path / "data" / "samples").mkdir(parents=True)
    (tmp_path / "data" / "labels" / "auto_samples").mkdir(parents=True)
    for image_name in ("bus.jpg", "zidane.jpg"):
        (tmp_path / "data" / "samples" / image_name).write_bytes(b"fake-image")
    for label_name in ("bus.txt", "zidane.txt"):
        (tmp_path / "data" / "labels" / "auto_samples" / label_name).write_text(
            "0 0.5 0.5 0.4 0.4\n",
            encoding="utf-8",
        )

    datasets = prepare_yolo10_smoke_datasets(tmp_path)

    assert set(datasets) == {"detect"}
    detect_yaml = Path(datasets["detect"])
    payload = yaml.safe_load(detect_yaml.read_text(encoding="utf-8"))
    assert payload["nc"] == 1
    assert payload["names"] == ["target"]
    assert (detect_yaml.parent / "labels" / "val" / "zidane.txt").read_text(encoding="utf-8").strip() == (
        "0 0.500000 0.500000 0.400000 0.400000"
    )


def test_ensure_yolo10_smoke_weights_uses_official_detect_weight(tmp_path, monkeypatch):
    captured = {}

    def fake_download(weights_name: str, target: Path, on_step=None):
        captured["weights_name"] = weights_name
        captured["target"] = target
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("fake-weight", encoding="utf-8")
        return str(target)

    monkeypatch.setattr("yolov8.utils.yolo_modern_smoke._download_official_weight", fake_download)

    case, weight_path = ensure_yolo10_smoke_weights(project_root=tmp_path)

    assert case.display_name == "YOLO10 检测"
    assert case.model_cfg_relpath.endswith("cfg/models/v10/yolov10n.yaml")
    assert captured["weights_name"] == "yolov10n.pt"
    assert Path(weight_path).name == "yolov10n.pt"
