import json
import time

import cv2
import numpy as np

from yolov8.apps.audit_logger import AuditLogger
from yolov8.apps.alert_rule_engine import AlertRuleEngine
from yolov8.apps.nvr_clipper import NVRClipper
from yolov8.core.alert_evidence import AlertEvidenceCoordinator


class EvidenceConfig:
    values = {
        "audit.sqlite_timeout_sec": 2.0,
        "audit.queue_get_timeout_sec": 0.01,
        "audit.batch_size": 1,
        "audit.flush_interval_sec": 0.01,
        "audit.writer_join_timeout_sec": 2.0,
        "audit.queue_maxsize": 32,
        "audit.alert_enqueue_timeout_sec": 0.2,
        "audit.clip_error_max_chars": 200,
    }

    def get(self, key, default=None):
        return self.values.get(key, default)


class NotificationProbe:
    def __init__(self):
        self.messages = []

    def send(self, **kwargs):
        self.messages.append(kwargs)


def test_real_mp4_and_sqlite_evidence_are_correlated_per_camera(tmp_path) -> None:
    audit = AuditLogger(db_path=str(tmp_path / "audit.db"), cfg=EvidenceConfig())
    notifications = NotificationProbe()
    clippers = {
        camera_id: NVRClipper(
            pre_sec=1.0,
            post_sec=0.0,
            fps=5,
            clips_dir=str(tmp_path / "clips" / f"camera_{camera_id}"),
            max_buffer_frames=10,
            worker_join_timeout_sec=2.0,
            sample_interval_sec=0.01,
        )
        for camera_id in (0, 1)
    }
    coordinator = AlertEvidenceCoordinator(
        audit_logger=audit,
        clipper_resolver=clippers.get,
        notification_hub=notifications,
        nvr_enabled=True,
    )
    rules_path = tmp_path / "rules.json"
    rules_path.write_text(
        json.dumps(
            [
                {
                    "id": "shared-rule",
                    "name": "Shared Rule",
                    "enabled": True,
                    "condition": {
                        "class_name": "person",
                        "min_count": 1,
                        "min_conf": 0.5,
                    },
                    "actions": ["log"],
                    "cooldown_sec": 60.0,
                }
            ]
        ),
        encoding="utf-8",
    )
    rule_engine = AlertRuleEngine(
        rules_file=str(rules_path),
        cfg=EvidenceConfig(),
        evidence_coordinator=coordinator,
    )
    assert rule_engine.load_rules() == 1
    rule_engine.enable_nvr(True)

    try:
        clippers[0].push_frame(np.full((96, 128, 3), (220, 20, 20), dtype=np.uint8))
        clippers[1].push_frame(np.full((96, 128, 3), (20, 220, 20), dtype=np.uint8))
        query_start = time.time() - 1.0
        detections = [
            {
                "class_name": "person",
                "conf": 0.9,
                "bbox": [0.1, 0.1, 0.5, 0.5],
                "track_id": 1,
            }
        ]
        assert len(rule_engine.evaluate(detections, cam_id=0)) == 1
        assert len(rule_engine.evaluate(detections, cam_id=1)) == 1

        deadline = time.monotonic() + 5.0
        rows = []
        while time.monotonic() < deadline:
            rows = audit.query_alerts(query_start, time.time() + 1.0)
            if (
                len(rows) == 2
                and all(row["clip_status"] == "ready" for row in rows)
                and len(notifications.messages) == 2
            ):
                break
            time.sleep(0.02)

        assert len(rows) == 2
        assert all(row["clip_status"] == "ready" for row in rows)
        assert {row["camera_id"] for row in rows} == {0, 1}
        assert len(notifications.messages) == 2

        for row in rows:
            clip_path = row["clip_path"]
            assert f"camera_{row['camera_id']}" in clip_path
            assert clip_path.endswith(f"_{row['id']}.mp4")
            capture = cv2.VideoCapture(clip_path)
            ok, frame = capture.read()
            capture.release()
            assert ok and frame is not None
            means = frame.mean(axis=(0, 1))
            if row["camera_id"] == 0:
                assert means[0] > means[1] * 2
            else:
                assert means[1] > means[0] * 2
    finally:
        for clipper in clippers.values():
            clipper.stop()
        audit.close()
