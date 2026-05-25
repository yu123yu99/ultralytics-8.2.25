from pathlib import Path

from yolov8.utils.yolo_ecosystem_capability_smoke import (
    run_all_ecosystem_capability_smokes,
    run_ecosystem_capability_smoke,
)


class _Ids:
    def __init__(self, values):
        self._values = values

    def tolist(self):
        return list(self._values)


class _Boxes:
    def __init__(self, count=1, ids=None):
        self._count = count
        self.id = _Ids(ids) if ids is not None else None

    def __len__(self):
        return self._count


class _Result:
    def __init__(self, count=1, ids=None):
        self.boxes = _Boxes(count=count, ids=ids)


def test_run_ecosystem_capability_smoke_executes_enabled_predict_track_export(tmp_path, monkeypatch):
    def fake_ensure_weights(family, *, project_root=None, on_step=None):
        return "YOLOX", str(Path(project_root or tmp_path) / "weights" / "yolox_nano.pth")

    def fake_pick_frames(project_root=None):
        return "frame1.jpg", "frame2.jpg"

    class _Profile:
        family = "yolox"

        def capability_enabled(self, capability):
            return capability in {"predict", "track", "export"}

        def capability_reason(self, capability):
            return ""

    class _Model:
        def predict(self, source, **kwargs):
            return [_Result(count=2)]

        def track(self, source, **kwargs):
            return [_Result(count=2, ids=[1, 2] if source == "frame2.jpg" else [1])]

        def export(self, **kwargs):
            return str(Path(tmp_path) / "exports" / "demo.onnx")

    monkeypatch.setattr("yolov8.utils.yolo_ecosystem_capability_smoke._ensure_smoke_weights", fake_ensure_weights)
    monkeypatch.setattr("yolov8.utils.yolo_ecosystem_capability_smoke._pick_source_frames", fake_pick_frames)
    monkeypatch.setattr("yolov8.utils.yolo_ecosystem_capability_smoke.load_yolo_family_model", lambda weights: (_Model(), _Profile()))

    result = run_ecosystem_capability_smoke("yolox", project_root=tmp_path, device="cpu")

    assert result.family == "yolox"
    assert result.predict_enabled is True
    assert result.predict_count == 2
    assert result.track_enabled is True
    assert result.track_ids == [1, 2]
    assert result.export_enabled is True
    assert result.export_output_path.endswith("demo.onnx")


def test_run_ecosystem_capability_smoke_keeps_disabled_export_reason(tmp_path, monkeypatch):
    def fake_ensure_weights(family, *, project_root=None, on_step=None):
        return "PP-YOLOE", str(Path(project_root or tmp_path) / "weights" / "ppyoloe.pdparams")

    def fake_pick_frames(project_root=None):
        return "frame1.jpg", "frame2.jpg"

    class _Profile:
        family = "ppyoloe"

        def capability_enabled(self, capability):
            return capability in {"predict", "track"}

        def capability_reason(self, capability):
            return "paddle2onnx ABI 不兼容" if capability == "export" else ""

    class _Model:
        def predict(self, source, **kwargs):
            return [_Result(count=1)]

        def track(self, source, **kwargs):
            return [_Result(count=1, ids=[7])]

    monkeypatch.setattr("yolov8.utils.yolo_ecosystem_capability_smoke._ensure_smoke_weights", fake_ensure_weights)
    monkeypatch.setattr("yolov8.utils.yolo_ecosystem_capability_smoke._pick_source_frames", fake_pick_frames)
    monkeypatch.setattr("yolov8.utils.yolo_ecosystem_capability_smoke.load_yolo_family_model", lambda weights: (_Model(), _Profile()))

    result = run_ecosystem_capability_smoke("ppyoloe", project_root=tmp_path, device="cpu")

    assert result.predict_enabled is True
    assert result.track_enabled is True
    assert result.export_enabled is False
    assert result.export_output_path == ""
    assert "ABI" in result.export_reason


def test_run_all_ecosystem_capability_smokes_preserves_order(monkeypatch):
    monkeypatch.setattr(
        "yolov8.utils.yolo_ecosystem_capability_smoke.run_ecosystem_capability_smoke",
        lambda family, **kwargs: type("SmokeResult", (), {"family": family})(),
    )

    results = run_all_ecosystem_capability_smokes(("yolor", "yolox", "ppyoloe"))

    assert [item.family for item in results] == ["yolor", "yolox", "ppyoloe"]
