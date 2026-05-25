from pathlib import Path

from yolov8.utils.yolo_ecosystem_detect_smoke import (
    ensure_ecosystem_detect_smoke_weights,
    prepare_ecosystem_detect_smoke_dataset,
    run_ecosystem_detect_runtime_smoke,
)


def test_prepare_ecosystem_detect_smoke_dataset_reuses_legacy_smoke_layout(tmp_path):
    (tmp_path / "data" / "samples").mkdir(parents=True)
    (tmp_path / "data" / "labels" / "auto_samples").mkdir(parents=True)
    (tmp_path / "yolov8").mkdir(parents=True)
    (tmp_path / "yolov8" / "smoke_classes.yaml").write_text(
        "names:\n  0: person\n  5: bus\n  32: sports ball\n",
        encoding="utf-8",
    )
    for image_name in ("bus.jpg", "zidane.jpg"):
        (tmp_path / "data" / "samples" / image_name).write_bytes(b"fake-image")
    (tmp_path / "data" / "labels" / "auto_samples" / "bus.txt").write_text(
        "5 0.5 0.5 0.4 0.4\n",
        encoding="utf-8",
    )
    (tmp_path / "data" / "labels" / "auto_samples" / "zidane.txt").write_text(
        "0 0.3 0.3 0.2 0.2\n32 0.7 0.7 0.2 0.2\n",
        encoding="utf-8",
    )

    data_yaml = Path(prepare_ecosystem_detect_smoke_dataset(tmp_path))
    assert data_yaml.exists()
    assert (data_yaml.parent / "images" / "train" / "bus.jpg").exists()
    assert (data_yaml.parent / "labels" / "val" / "zidane.txt").exists()


def test_ensure_ecosystem_detect_smoke_weights_uses_family_case_mapping(tmp_path, monkeypatch):
    captured = {}

    def fake_download(url: str, target: Path, on_step=None):
        captured["url"] = url
        captured["target"] = target
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("fake-weight", encoding="utf-8")
        return str(target)

    monkeypatch.setattr("yolov8.utils.yolo_ecosystem_detect_smoke._download_file", fake_download)

    case, weight_path = ensure_ecosystem_detect_smoke_weights("yolox", project_root=tmp_path)

    assert case.display_name == "YOLOX"
    assert case.weights_name == "yolox_nano.pth"
    assert captured["url"].endswith("/yolox_nano.pth")
    assert Path(weight_path).name == "yolox_nano.pth"


def test_run_ecosystem_detect_runtime_smoke_delegates_ppyoloe(tmp_path, monkeypatch):
    class _Result:
        dataset_yaml = str(tmp_path / "data.yaml")
        source_weights = str(tmp_path / "ppyoloe.pdparams")
        train_save_dir = str(tmp_path / "runs" / "train")
        trained_weights = str(tmp_path / "runs" / "train" / "weights" / "best.pdparams")
        pre_validation_metrics = {"mAP50": 0.3, "Precision": 0.4}
        post_validation_metrics = {"mAP50": 0.5, "Recall": 0.6}

    monkeypatch.setattr(
        "yolov8.utils.yolo_ecosystem_detect_smoke.run_ppyoloe_runtime_smoke",
        lambda **kwargs: _Result(),
    )

    result = run_ecosystem_detect_runtime_smoke("ppyoloe", project_root=tmp_path)

    assert result.family == "ppyoloe"
    assert result.display_name == "PP-YOLOE"
    assert result.pre_validation_metrics["mAP50"] == 0.3
    assert result.post_validation_metrics["Recall"] == 0.6


def test_run_ecosystem_detect_runtime_smoke_auto_installs_and_runs(tmp_path, monkeypatch):
    runtime_calls = {}

    class _Runtime:
        family = "yolor"
        display_name = "YOLOR"
        root_dir = str(tmp_path / "runtime")
        available = True

        def describe(self):
            return "ok"

    def fake_resolve_runtime(*args, **kwargs):
        runtime_calls["resolve_runtime"] = kwargs
        return _Runtime()

    def fake_prepare_dataset(project_root=None):
        dataset_root = Path(project_root or tmp_path) / "data" / "fake_ecosystem_smoke"
        dataset_root.mkdir(parents=True, exist_ok=True)
        data_yaml = dataset_root / "data.yaml"
        data_yaml.write_text("train: images/train\nval: images/val\nnc: 1\nnames: [target]\n", encoding="utf-8")
        return str(data_yaml)

    def fake_ensure_weights(family, *, project_root=None, on_step=None):
        target = Path(project_root or tmp_path) / "weights" / f"{family}.pt"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("fake-weight", encoding="utf-8")
        return (
            type("Case", (), {"family": family, "display_name": "YOLOR", "imgsz": 640, "cfg": "", "hyp": ""})(),
            str(target),
        )

    def fake_validate(runtime, **kwargs):
        runtime_calls.setdefault("validate", []).append(kwargs)
        return type("Val", (), {"metrics": {"mAP50": 0.4, "mAP50-95": 0.3, "Precision": 0.5, "Recall": 0.6}})()

    def fake_train(runtime, **kwargs):
        runtime_calls["train"] = kwargs
        weights_dir = Path(kwargs["project_dir"]) / kwargs["run_name"] / "weights"
        weights_dir.mkdir(parents=True, exist_ok=True)
        (weights_dir / "best.pt").write_text("best", encoding="utf-8")
        return type("Train", (), {"save_dir": str(Path(kwargs["project_dir"]) / kwargs["run_name"])})()

    monkeypatch.setattr("yolov8.utils.yolo_ecosystem_detect_smoke._resolve_runtime", fake_resolve_runtime)
    monkeypatch.setattr("yolov8.utils.yolo_ecosystem_detect_smoke.prepare_ecosystem_detect_smoke_dataset", fake_prepare_dataset)
    monkeypatch.setattr("yolov8.utils.yolo_ecosystem_detect_smoke.ensure_ecosystem_detect_smoke_weights", fake_ensure_weights)
    monkeypatch.setattr("yolov8.utils.yolo_ecosystem_detect_smoke.run_ecosystem_validation", fake_validate)
    monkeypatch.setattr("yolov8.utils.yolo_ecosystem_detect_smoke.run_ecosystem_training", fake_train)

    result = run_ecosystem_detect_runtime_smoke("yolor", project_root=tmp_path, auto_install_runtime=True)

    assert result.family == "yolor"
    assert result.pre_validation_metrics["mAP50"] == 0.4
    assert result.post_validation_metrics["Precision"] == 0.5
    assert runtime_calls["train"]["device"] == "cpu"


def test_run_ecosystem_detect_runtime_smoke_quick_mode_skips_prevalidation(tmp_path, monkeypatch):
    runtime_calls = {"validate": 0}

    class _Runtime:
        family = "yolov4"
        display_name = "YOLOv4/Darknet"
        root_dir = str(tmp_path / "runtime")
        available = True

        def describe(self):
            return "ok"

    def fake_prepare_dataset(project_root=None):
        dataset_root = Path(project_root or tmp_path) / "data" / "fake_ecosystem_smoke"
        dataset_root.mkdir(parents=True, exist_ok=True)
        data_yaml = dataset_root / "data.yaml"
        data_yaml.write_text("train: images/train\nval: images/val\nnc: 1\nnames: [target]\n", encoding="utf-8")
        return str(data_yaml)

    def fake_ensure_weights(family, *, project_root=None, on_step=None):
        target = Path(project_root or tmp_path) / "weights" / f"{family}.weights"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("fake-weight", encoding="utf-8")
        return (
            type("Case", (), {"family": family, "display_name": "YOLOv4/Darknet", "imgsz": 256, "cfg": "", "hyp": ""})(),
            str(target),
        )

    def fake_validate(runtime, **kwargs):
        runtime_calls["validate"] += 1
        return type("Val", (), {"metrics": {"mAP50": 0.2, "mAP50-95": 0.1, "Precision": 0.3, "Recall": 0.4}})()

    def fake_train(runtime, **kwargs):
        runtime_calls["train"] = kwargs
        weights_dir = Path(kwargs["project_dir"]) / kwargs["run_name"] / "weights"
        weights_dir.mkdir(parents=True, exist_ok=True)
        (weights_dir / "best.weights").write_text("best", encoding="utf-8")
        return type("Train", (), {"save_dir": str(Path(kwargs["project_dir"]) / kwargs["run_name"])})()

    monkeypatch.setattr("yolov8.utils.yolo_ecosystem_detect_smoke._resolve_runtime", lambda *args, **kwargs: _Runtime())
    monkeypatch.setattr("yolov8.utils.yolo_ecosystem_detect_smoke.prepare_ecosystem_detect_smoke_dataset", fake_prepare_dataset)
    monkeypatch.setattr("yolov8.utils.yolo_ecosystem_detect_smoke.ensure_ecosystem_detect_smoke_weights", fake_ensure_weights)
    monkeypatch.setattr("yolov8.utils.yolo_ecosystem_detect_smoke.run_ecosystem_validation", fake_validate)
    monkeypatch.setattr("yolov8.utils.yolo_ecosystem_detect_smoke.run_ecosystem_training", fake_train)

    result = run_ecosystem_detect_runtime_smoke("yolov4", project_root=tmp_path, verification_mode="quick")

    assert runtime_calls["validate"] == 1
    assert result.pre_validation_metrics["mAP50"] == 0.0
    assert result.post_validation_metrics["Recall"] == 0.4
