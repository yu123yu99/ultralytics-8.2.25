from pathlib import Path

from yolov8.utils.yolo_legacy_track_smoke import (
    run_legacy_track_smoke,
)


def test_run_legacy_track_smoke_uses_segment_bridge_and_returns_ids(tmp_path, monkeypatch):
    runtime_calls = []

    class _Runtime:
        available = True

        def describe(self):
            return ""

    def fake_discover_runtime(family: str, config=None):
        assert family == "yolov5"
        return _Runtime()

    def fake_ensure_weights(family, task_type, *, project_root=None, on_step=None):
        assert family == "yolov5"
        assert task_type == "segment"
        return (
            type("Case", (), {"display_name": "YOLOv5 实例分割跟踪", "imgsz": 320})(),
            str(Path(project_root or tmp_path) / "weights" / "yolov5n-seg.pt"),
        )

    def fake_pick_frames(project_root=None):
        return "frame1.jpg", "frame2.jpg"

    class _Boxes:
        def __init__(self, ids):
            self.id = type("_Ids", (), {"tolist": lambda self_: ids})()

    class _Result:
        def __init__(self, ids):
            self.boxes = _Boxes(ids)

    class _Adapter:
        def track(self, source, **kwargs):
            runtime_calls.append((source, kwargs))
            return [_Result([1] if source == "frame1.jpg" else [1, 2])]

    monkeypatch.setattr("yolov8.utils.yolo_legacy_track_smoke.discover_legacy_runtime", fake_discover_runtime)
    monkeypatch.setattr("yolov8.utils.yolo_legacy_track_smoke.ensure_legacy_export_smoke_weights", fake_ensure_weights)
    monkeypatch.setattr("yolov8.utils.yolo_legacy_track_smoke._pick_source_frames", fake_pick_frames)
    monkeypatch.setattr("yolov8.utils.yolo_legacy_track_smoke.create_legacy_predict_adapter", lambda runtime, weights: _Adapter())

    result = run_legacy_track_smoke(
        "yolov5",
        project_root=tmp_path,
        device="cpu",
    )

    assert result.family == "yolov5"
    assert result.first_track_ids == [1]
    assert result.second_track_ids == [1, 2]
    assert len(runtime_calls) == 2
    assert runtime_calls[0][1]["persist"] is True
