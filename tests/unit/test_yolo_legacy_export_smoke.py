from pathlib import Path

from yolov8.utils.yolo_legacy_export_smoke import (
    ensure_legacy_export_smoke_weights,
    run_legacy_export_smoke,
)


def test_ensure_legacy_export_smoke_weights_prefers_local_candidates(tmp_path):
    local_weight = tmp_path / "yolov8" / "weights" / "yolov5n-cls.pt"
    local_weight.parent.mkdir(parents=True, exist_ok=True)
    local_weight.write_text("fake-weight", encoding="utf-8")

    case, weight_path = ensure_legacy_export_smoke_weights("yolov5", "classify", project_root=tmp_path)

    assert case.display_name == "YOLOv5 分类"
    assert Path(weight_path) == local_weight.resolve()


def test_ensure_legacy_export_smoke_weights_uses_download_mapping(tmp_path, monkeypatch):
    captured = {}

    def fake_download(url: str, target: Path, on_step=None):
        captured["url"] = url
        captured["target"] = target
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("downloaded", encoding="utf-8")
        return str(target)

    monkeypatch.setattr("yolov8.utils.yolo_legacy_export_smoke._download_file", fake_download)

    case, weight_path = ensure_legacy_export_smoke_weights("yolov5", "segment", project_root=tmp_path)

    assert case.display_name == "YOLOv5 分割"
    assert captured["url"].endswith("/yolov5n-seg.pt")
    assert Path(weight_path).name == "yolov5n-seg.pt"


def test_run_legacy_export_smoke_resolves_runtime_and_calls_export(tmp_path, monkeypatch):
    runtime_dir = tmp_path / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    weight_path = tmp_path / "weights" / "yolov5n-cls.pt"
    weight_path.parent.mkdir(parents=True, exist_ok=True)
    weight_path.write_text("weights", encoding="utf-8")
    export_output = tmp_path / "runs" / "legacy_export_smoke" / "yolov5" / "classify" / "demo.onnx"

    class _Runtime:
        family = "yolov5"
        display_name = "YOLOv5"
        root_dir = str(runtime_dir)
        available = True

        def describe(self):
            return "ok"

    monkeypatch.setattr("yolov8.utils.yolo_legacy_export_smoke.discover_legacy_runtime", lambda *args, **kwargs: _Runtime())
    monkeypatch.setattr(
        "yolov8.utils.yolo_legacy_export_smoke.ensure_legacy_export_smoke_weights",
        lambda *args, **kwargs: (
            type("Case", (), {"display_name": "YOLOv5 分类", "imgsz": 224, "export_format": "onnx"})(),
            str(weight_path),
        ),
    )

    def fake_run_export(runtime, **kwargs):
        export_output.parent.mkdir(parents=True, exist_ok=True)
        export_output.write_bytes(b"onnx")
        return type("Result", (), {"path": str(export_output)})()

    monkeypatch.setattr("yolov8.utils.yolo_legacy_export_smoke.run_legacy_export", fake_run_export)

    result = run_legacy_export_smoke("yolov5", "classify", project_root=tmp_path, device="cpu")

    assert result.family == "yolov5"
    assert result.task_type == "classify"
    assert result.output_path == str(export_output)
    assert result.export_format == "onnx"
    assert result.device == "cpu"
