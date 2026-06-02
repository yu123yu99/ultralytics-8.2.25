from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import pytest

from yolov8.utils import ops_governance_storage as storage
from yolov8.utils.ops_feature_hub import (
    evaluate_camera_health_and_degrade,
    generate_camera_health_period_report,
    save_camera_inference_policy,
)
from yolov8.utils.ops_feature_hub_compat import _to_bool as facade_to_bool
from yolov8.utils.ops_feature_hub_compat_common import _to_bool


def _write_index(path: Path, key: str, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({key: rows}, ensure_ascii=False), encoding="utf-8")


@pytest.mark.parametrize(
    ("value", "default", "expected"),
    [
        ("false", True, False),
        ("0.0", True, False),
        ("2", False, True),
        ("unknown", True, True),
        ("", False, False),
        (None, True, True),
        ("在线", False, True),
        ("离线", True, False),
        ("启用", False, True),
        ("关闭", True, False),
        (float("inf"), True, True),
        (float("nan"), False, False),
    ],
)
def test_common_bool_parser_handles_shared_input_shapes(value, default, expected):
    assert _to_bool(value, default) is expected
    assert facade_to_bool(value, default) is expected


def test_camera_health_evaluation_uses_common_bool_parser(tmp_path):
    for camera_id in ("cam-default", "cam-off", "cam-on"):
        save_camera_inference_policy(
            camera_id,
            camera_id,
            source=f"rtsp://{camera_id}",
            confidence=0.25,
            project_root=tmp_path,
        )

    records = evaluate_camera_health_and_degrade(
        project_root=tmp_path,
        stats_by_camera={
            "cam-default": {"fps": 12, "online": "unknown", "last_seen": time.time()},
            "cam-off": {"fps": 12, "online": "0.0", "last_seen": time.time()},
            "cam-on": {"fps": 12, "online": "2", "last_seen": time.time()},
        },
        persist=False,
    )
    by_id = {record.camera_id: record for record in records}

    assert by_id["cam-default"].online is True
    assert by_id["cam-off"].online is False
    assert by_id["cam-on"].online is True


def test_storage_and_runtime_use_common_bool_parser(tmp_path):
    policy = storage._set_ops_center_storage_policy_impl(
        project_root=tmp_path,
        cleanup_enabled="unknown",
        compress="关闭",
    )

    assert policy.cleanup_enabled is True
    assert policy.compress is False

    checked_at = "2026-06-02 09:00:00"
    _write_index(
        tmp_path / "runs" / "ops_center" / "camera_health_records.json",
        "records",
        [
            {
                "checked_at": checked_at,
                "records": [
                    {
                        "camera_id": "cam-a",
                        "camera_label": "A",
                        "checked_at": checked_at,
                        "score": 80.0,
                        "status": "健康",
                        "fps": 8.0,
                        "online": "0.0",
                    },
                    {
                        "camera_id": "cam-b",
                        "camera_label": "B",
                        "checked_at": checked_at,
                        "score": 85.0,
                        "status": "健康",
                        "fps": 9.0,
                        "online": "2",
                    },
                ],
            }
        ],
    )

    report = generate_camera_health_period_report(
        project_root=tmp_path,
        period="daily",
        now=datetime(2026, 6, 2, 12, 0, 0),
    )

    assert report.offline_event_count == 1
    assert report.camera_count == 2
