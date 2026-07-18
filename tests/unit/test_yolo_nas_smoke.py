from pathlib import Path

import yaml

from yolov8.utils.yolo_nas_smoke import (
    ensure_yolo_nas_smoke_weights,
    prepare_yolo_nas_smoke_dataset,
    run_yolo_nas_runtime_smoke,
)


def test_prepare_yolo_nas_smoke_dataset_creates_detect_layout(tmp_path):
    (tmp_path / "data" / "samples").mkdir(parents=True)
    (tmp_path / "data" / "labels" / "auto_samples").mkdir(parents=True)
    (tmp_path / "yolov8").mkdir(parents=True)
    for image_name in ("bus.jpg", "zidane.jpg"):
        (tmp_path / "data" / "samples" / image_name).write_bytes(b"fake-image")
    (tmp_path / "data" / "labels" / "auto_samples" / "bus.txt").write_text(
        "5 0.5 0.5 0.4 0.4\n",
        encoding="utf-8",
    )
    (tmp_path / "data" / "labels" / "auto_samples" / "zidane.txt").write_text(
        "0 0.5 0.5 0.4 0.4\n27 0.4 0.4 0.1 0.1\n",
        encoding="utf-8",
    )
    (tmp_path / "yolov8" / "smoke_classes.yaml").write_text(
        yaml.safe_dump({"names": {index: f"class_{index}" for index in range(80)}}, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

    data_yaml = Path(prepare_yolo_nas_smoke_dataset(tmp_path))
    payload = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))

    assert "path" not in payload
    assert payload["train"] == "images/train"
    assert payload["val"] == "images/val"
    assert payload["nc"] == 80
    assert len(payload["names"]) == 80
    assert (data_yaml.parent / "labels" / "train" / "bus.txt").read_text(encoding="utf-8").strip() == "5 0.5 0.5 0.4 0.4"
    assert (data_yaml.parent / "images" / "val" / "zidane.jpg").exists()


def test_ensure_yolo_nas_smoke_weights_uses_variant_mapping(tmp_path):
    case, weight_path = ensure_yolo_nas_smoke_weights("yolo_nas_m", project_root=tmp_path)

    assert case.display_name == "YOLO-NAS M"
    assert case.weights_name == "yolo_nas_m_coco.pth"
    assert Path(weight_path).name == "yolo_nas_m_coco.pth"


def test_run_yolo_nas_runtime_smoke_uses_bridge_and_returns_metrics(tmp_path, monkeypatch):
    runtime_calls = {"validate": [], "train": []}

    class _Runtime:
        available = True

        def describe(self):
            return ""

    def fake_discover_runtime(family: str, config=None):
        assert family == "yolo_nas"
        return _Runtime()

    def fake_prepare_dataset(project_root=None):
        dataset_root = Path(project_root or tmp_path) / "data" / "fake_yolo_nas_smoke"
        dataset_root.mkdir(parents=True, exist_ok=True)
        data_yaml = dataset_root / "data.yaml"
        data_yaml.write_text("path: fake\ntrain: fake\nval: fake\nnc: 1\nnames: [target]\n", encoding="utf-8")
        return str(data_yaml)

    def fake_ensure_weights(variant="yolo_nas_s", *, project_root=None, on_step=None):
        return (
            type("Case", (), {"variant": variant, "display_name": "YOLO-NAS S", "default_imgsz": 320})(),
            str(Path(project_root or tmp_path) / "weights" / f"{variant}_coco.pth"),
        )

    def fake_validate(runtime, **kwargs):
        runtime_calls["validate"].append(kwargs)
        return type("ValResult", (), {"metrics": {"mAP50": 0.66, "mAP50-95": 0.51}})()

    def fake_train(runtime, **kwargs):
        runtime_calls["train"].append(kwargs)
        save_dir = Path(kwargs["project_dir"]) / kwargs["run_name"]
        weights_dir = save_dir / "weights"
        weights_dir.mkdir(parents=True, exist_ok=True)
        (weights_dir / "best.pth").write_text("best", encoding="utf-8")
        return type("TrainResult", (), {"save_dir": str(save_dir)})()

    monkeypatch.setattr("yolov8.utils.yolo_nas_smoke.discover_ecosystem_runtime", fake_discover_runtime)
    monkeypatch.setattr("yolov8.utils.yolo_nas_smoke.prepare_yolo_nas_smoke_dataset", fake_prepare_dataset)
    monkeypatch.setattr("yolov8.utils.yolo_nas_smoke.ensure_yolo_nas_smoke_weights", fake_ensure_weights)
    monkeypatch.setattr("yolov8.utils.yolo_nas_smoke.run_ecosystem_validation", fake_validate)
    monkeypatch.setattr("yolov8.utils.yolo_nas_smoke.run_ecosystem_training", fake_train)

    result = run_yolo_nas_runtime_smoke(
        variant="yolo_nas_s",
        project_root=tmp_path,
        device="cpu",
        batch=1,
    )

    assert result.variant == "yolo_nas_s"
    assert Path(result.trained_weights).name == "best.pth"
    assert result.pre_validation_metrics["mAP50"] == 0.66
    assert result.post_validation_metrics["mAP50-95"] == 0.51
    assert len(runtime_calls["validate"]) == 2
    assert len(runtime_calls["train"]) == 1
    assert runtime_calls["train"][0]["weights"].endswith("yolo_nas_s_coco.pth")
