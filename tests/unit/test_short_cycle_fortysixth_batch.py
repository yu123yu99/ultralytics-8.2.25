from __future__ import annotations

from types import SimpleNamespace

import pytest

from yolov8.utils.ops_feature_hub import (
    get_camera_inference_policy,
    list_camera_inference_policies,
    save_camera_inference_policy,
    save_camera_inference_policy_batch,
)
from yolov8.utils.ops_feature_hub_compat_paths import _camera_policy_path
from yolov8.utils.ops_feature_hub_compat_state import _write_list_payload


def test_camera_policy_save_normalizes_bad_config_fields(tmp_path):
    policy = save_camera_inference_policy(
        " cam-a ",
        123,
        source=None,
        model_path=None,
        confidence="bad",
        roi=None,
        alert_rule=123,
        enabled="false",
        project_root=tmp_path,
    )

    assert policy.camera_id == "cam-a"
    assert policy.camera_label == "123"
    assert policy.source == ""
    assert policy.model_path == ""
    assert policy.confidence == 0.25
    assert policy.roi == ""
    assert policy.alert_rule == "123"
    assert policy.enabled is False

    with pytest.raises(ValueError, match="camera_id"):
        save_camera_inference_policy("", "blank", project_root=tmp_path)


def test_camera_policy_list_normalizes_bad_history_records(tmp_path):
    _write_list_payload(
        _camera_policy_path(tmp_path),
        "policies",
        [
            {
                "camera_id": 123,
                "camera_label": None,
                "source": None,
                "model_path": None,
                "confidence": "1e309",
                "roi": None,
                "alert_rule": 456,
                "enabled": "0.0",
                "updated_at": None,
            },
            {
                "camera_id": " ",
                "camera_label": "blank id",
                "confidence": 0.9,
            },
            "bad row",
        ],
    )

    records = list_camera_inference_policies(project_root=tmp_path)

    assert len(records) == 1
    assert records[0].camera_id == "123"
    assert records[0].camera_label == "123"
    assert records[0].source == ""
    assert records[0].model_path == ""
    assert records[0].confidence == 0.25
    assert records[0].roi == ""
    assert records[0].alert_rule == "456"
    assert records[0].enabled is False
    assert records[0].updated_at == ""


def test_camera_policy_batch_reuses_existing_defaults_and_common_bool(tmp_path):
    save_camera_inference_policy(
        "cam-a",
        "A",
        source="rtsp://cam-a",
        confidence=0.4,
        project_root=tmp_path,
    )

    updated = save_camera_inference_policy_batch(
        [
            {"camera_id": "cam-a", "confidence": "bad"},
            {"camera_id": "cam-b", "camera_label": "B", "confidence": "0.75"},
            {"camera_id": "", "confidence": 0.8},
            "bad row",
        ],
        enabled="off",
        project_root=tmp_path,
    )

    assert len(updated) == 2
    by_id = {item.camera_id: item for item in updated}
    assert by_id["cam-a"].confidence == 0.4
    assert by_id["cam-b"].confidence == 0.75
    assert all(item.enabled is False for item in updated)
    assert get_camera_inference_policy("cam-a", project_root=tmp_path).enabled is False


def test_multisite_camera_policy_helpers_parse_string_enabled_fields():
    from yolov8.governance.ops_governance_site_merge_store import _policy_to_row
    from yolov8.utils.ops_multi_site_registry_common import _camera_policy_signature

    assert _camera_policy_signature({"camera_id": "cam-a", "enabled": "false"})[-1] is False

    row = _policy_to_row(
        SimpleNamespace(
            camera_id="cam-a",
            camera_label="A",
            confidence="bad",
            enabled="0.0",
        )
    )

    assert row["camera_id"] == "cam-a"
    assert row["confidence"] == 0.25
    assert row["enabled"] is False
