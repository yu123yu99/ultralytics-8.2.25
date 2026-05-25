from __future__ import annotations

import json
from pathlib import Path

from yolov8.utils.detection_recorder import DetectionRecorder


class _Box:
    cls = [0]
    conf = [0.92]
    xyxy = [[10, 20, 30, 45]]


class _Boxes:
    def __len__(self):
        return 1

    def __getitem__(self, index):
        if index != 0:
            raise IndexError(index)
        return _Box()


class _Result:
    boxes = _Boxes()
    names = {0: "car"}
    path = "frame.jpg"


def test_detection_recorder_records_queries_stats_and_exports(tmp_path: Path):
    recorder = DetectionRecorder(db_path=str(tmp_path / "detections.db"))

    detection_id = recorder.record_detection(
        _Result(),
        source_type="image",
        source_path="frame.jpg",
        model_name="demo.pt",
        processing_time=0.1,
        fps=10.0,
    )

    assert isinstance(detection_id, int)
    records = recorder.query_detections(class_name="car", min_confidence=0.5)
    assert len(records) == 1
    assert records[0]["total_detections"] == 1
    assert records[0]["detection_data"][0]["class_name"] == "car"

    details = recorder.get_detection_details(detection_id)
    assert details[0]["bbox_w"] == 20
    assert details[0]["bbox_h"] == 25

    stats = recorder.get_statistics()
    assert stats["total_detections"] == 1
    assert stats["total_boxes"] == 1
    assert stats["class_statistics"]["car"]["count"] == 1
    assert stats["daily_statistics"]

    db_stats = recorder.get_database_statistics()
    assert db_stats["total_detections"] == 1
    assert db_stats["by_model"]["demo.pt"] == 1

    json_path = tmp_path / "exports" / "detections.json"
    csv_path = tmp_path / "exports" / "detections.csv"
    assert recorder.export_to_json(str(json_path)) is True
    assert recorder.export_to_csv(str(csv_path)) is True
    assert json.loads(json_path.read_text(encoding="utf-8"))[0]["details"][0]["class_name"] == "car"
    assert "car" in csv_path.read_text(encoding="utf-8-sig")

    recorder._close_all_connections()
