from pathlib import Path

import yaml

from yolov8.utils.yolo26_smoke import (
    ensure_yolo26_smoke_weights,
    prepare_yolo26_smoke_datasets,
)


def test_prepare_yolo26_smoke_datasets_creates_all_task_layouts(tmp_path):
    (tmp_path / "data" / "samples").mkdir(parents=True)
    (tmp_path / "data" / "labels" / "auto_samples").mkdir(parents=True)
    for image_name in ("bus.jpg", "zidane.jpg"):
        (tmp_path / "data" / "samples" / image_name).write_bytes(b"fake-image")
    for label_name in ("bus.txt", "zidane.txt"):
        (tmp_path / "data" / "labels" / "auto_samples" / label_name).write_text(
            "0 0.5 0.5 0.4 0.4\n",
            encoding="utf-8",
        )

    datasets = prepare_yolo26_smoke_datasets(tmp_path)

    assert set(datasets) == {"detect", "segment", "classify", "pose", "obb"}

    detect_yaml = Path(datasets["detect"])
    detect_payload = yaml.safe_load(detect_yaml.read_text(encoding="utf-8"))
    assert "path" not in detect_payload
    assert detect_payload["train"] == "images/train"
    assert detect_payload["val"] == "images/val"
    assert detect_payload["nc"] == 1
    assert detect_payload["names"] == ["target"]
    assert (detect_yaml.parent / "labels" / "train" / "bus.txt").read_text(encoding="utf-8").strip() == (
        "0 0.500000 0.500000 0.400000 0.400000"
    )

    segment_yaml = Path(datasets["segment"])
    segment_tokens = (segment_yaml.parent / "labels" / "val" / "zidane.txt").read_text(encoding="utf-8").split()
    assert len(segment_tokens) == 9

    pose_yaml = Path(datasets["pose"])
    pose_payload = yaml.safe_load(pose_yaml.read_text(encoding="utf-8"))
    pose_tokens = (pose_yaml.parent / "labels" / "train" / "bus.txt").read_text(encoding="utf-8").split()
    assert pose_payload["kpt_shape"] == [17, 3]
    assert pose_payload["flip_idx"] == list(range(17))
    assert len(pose_tokens) == 56

    obb_yaml = Path(datasets["obb"])
    obb_tokens = (obb_yaml.parent / "labels" / "val" / "bus.txt").read_text(encoding="utf-8").split()
    assert len(obb_tokens) == 9

    classify_root = Path(datasets["classify"])
    assert (classify_root / "train" / "person" / "zidane.jpg").exists()
    assert (classify_root / "val" / "vehicle" / "bus.jpg").exists()


def test_ensure_yolo26_smoke_weights_uses_task_mapping(tmp_path, monkeypatch):
    captured = {}

    def fake_download(weights_name: str, target: Path, on_step=None):
        captured["weights_name"] = weights_name
        captured["target"] = target
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("fake-weight", encoding="utf-8")
        return str(target)

    monkeypatch.setattr("yolov8.utils.yolo_modern_smoke._download_official_weight", fake_download)

    case, weight_path = ensure_yolo26_smoke_weights("pose", project_root=tmp_path)

    assert case.display_name == "YOLO26 姿态"
    assert case.weights_name == "yolo26n-pose.pt"
    assert captured["weights_name"] == "yolo26n-pose.pt"
    assert Path(weight_path).name == "yolo26n-pose.pt"
