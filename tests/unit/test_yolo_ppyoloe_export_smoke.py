
from yolov8.utils.yolo_ppyoloe_export_smoke import run_ppyoloe_export_smoke


def test_run_ppyoloe_export_smoke_returns_export_result(tmp_path, monkeypatch):
    runtime_dir = tmp_path / "ppyoloe"
    runtime_dir.mkdir(parents=True)
    calls = {}
    output_path = tmp_path / "runs" / "ppyoloe_export_smoke" / "ppyoloe_export_onnx" / "model.onnx"

    class _Runtime:
        family = "ppyoloe"
        display_name = "PP-YOLOE"
        root_dir = str(runtime_dir)
        available = True

    def fake_discover(family, config=None):
        assert family == "ppyoloe"
        return _Runtime()

    def fake_ensure(project_root=None, config=None, on_step=None):
        weight_path = tmp_path / "weights" / "ppyoloe_smoke" / "model.pdparams"
        weight_path.parent.mkdir(parents=True, exist_ok=True)
        weight_path.write_text("fake-weight", encoding="utf-8")
        return object(), str(weight_path)

    def fake_export(runtime, **kwargs):
        calls["runtime"] = runtime
        calls["kwargs"] = kwargs
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"onnx")
        return type("ExportResult", (), {"output_path": str(output_path)})()

    validation = object()

    monkeypatch.setattr("yolov8.utils.yolo_ppyoloe_export_smoke.discover_ecosystem_runtime", fake_discover)
    monkeypatch.setattr("yolov8.utils.yolo_ppyoloe_export_smoke.ensure_ppyoloe_smoke_weights", fake_ensure)
    monkeypatch.setattr("yolov8.utils.yolo_ppyoloe_export_smoke.run_ecosystem_export", fake_export)
    monkeypatch.setattr(
        "yolov8.utils.yolo_ppyoloe_export_smoke.validate_ppyoloe_onnx",
        lambda *args, **kwargs: validation,
    )

    result = run_ppyoloe_export_smoke(project_root=tmp_path, device="cpu")

    assert result.output_path == str(output_path)
    assert result.export_format == "onnx"
    assert result.device == "cpu"
    assert result.onnx_validation is validation
    assert calls["kwargs"]["weights"].endswith("model.pdparams")
    assert calls["kwargs"]["imgsz"] == 320
    assert calls["kwargs"]["export_format"] == "onnx"
