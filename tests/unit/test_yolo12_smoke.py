from pathlib import Path

import yaml

from yolov8.utils.yolo12_smoke import (
    ensure_yolo12_smoke_weights,
    prepare_yolo12_smoke_datasets,
    resolve_yolo12_smoke_sources,
)


def test_prepare_yolo12_smoke_datasets_creates_all_task_layouts(tmp_path):
    (tmp_path / "data" / "samples").mkdir(parents=True)
    (tmp_path / "data" / "labels" / "auto_samples").mkdir(parents=True)
    for image_name in ("bus.jpg", "zidane.jpg"):
        (tmp_path / "data" / "samples" / image_name).write_bytes(b"fake-image")
    for label_name in ("bus.txt", "zidane.txt"):
        (tmp_path / "data" / "labels" / "auto_samples" / label_name).write_text(
            "0 0.5 0.5 0.4 0.4\n",
            encoding="utf-8",
        )

    datasets = prepare_yolo12_smoke_datasets(tmp_path)

    assert set(datasets) == {"detect", "segment", "classify", "pose", "obb"}
    detect_payload = yaml.safe_load(Path(datasets["detect"]).read_text(encoding="utf-8"))
    pose_payload = yaml.safe_load(Path(datasets["pose"]).read_text(encoding="utf-8"))
    assert detect_payload["names"] == ["target"]
    assert pose_payload["kpt_shape"] == [17, 3]
    assert (Path(datasets["classify"]) / "train" / "person" / "zidane.jpg").exists()


def test_resolve_yolo12_smoke_sources_uses_weights_for_detect_and_cfg_for_segment(tmp_path, monkeypatch):
    def fake_download(weights_name: str, target: Path, on_step=None):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("fake-weight", encoding="utf-8")
        return str(target)

    monkeypatch.setattr("yolov8.utils.yolo_modern_smoke._download_official_weight", fake_download)

    detect_case, detect_pretrained, detect_train_source = resolve_yolo12_smoke_sources(
        "detect",
        project_root=tmp_path,
    )
    segment_case, segment_pretrained, segment_train_source = resolve_yolo12_smoke_sources(
        "segment",
        project_root=tmp_path,
    )

    assert detect_case.display_name == "YOLO12 检测"
    assert detect_pretrained.endswith("yolo12n.pt")
    assert detect_train_source == detect_pretrained
    assert segment_case.display_name == "YOLO12 分割"
    assert segment_pretrained == ""
    assert segment_train_source.endswith("cfg\\models\\12\\yolo12-seg.yaml")


def test_ensure_yolo12_smoke_weights_uses_detect_weight(tmp_path, monkeypatch):
    captured = {}

    def fake_download(weights_name: str, target: Path, on_step=None):
        captured["weights_name"] = weights_name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("fake-weight", encoding="utf-8")
        return str(target)

    monkeypatch.setattr("yolov8.utils.yolo_modern_smoke._download_official_weight", fake_download)

    case, weight_path = ensure_yolo12_smoke_weights(project_root=tmp_path)

    assert case.display_name == "YOLO12 检测"
    assert captured["weights_name"] == "yolo12n.pt"
    assert Path(weight_path).name == "yolo12n.pt"
