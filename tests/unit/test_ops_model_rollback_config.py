import os
import shutil
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

from yolov8.utils.ops_feature_hub_compat import (
    ModelReleaseObservationRecord,
    ModelReleaseRecord,
)
from yolov8.utils.ops_model_rollback import _upsert_model_rollback_approval, _parse_time

def test_model_rollback_approval_default_config(tmp_path):
    release = ModelReleaseRecord(
        release_id="rel_123",
        released_at="2026-06-04 12:00:00",
        model_path="yolov8/weights/new.pt",
        previous_model_path="yolov8/weights/old.pt",
        dataset_path="data.yaml"
    )
    
    observation = ModelReleaseObservationRecord(
        observation_id="obs_123",
        release_id="rel_123",
        window_key="w_24h",
        window_label="24小时观察",
        generated_at="2026-06-04 14:00:00",
        release_at="2026-06-04 12:00:00",
        verdict="高风险",
        ticket_id="TICKET-001"
    )
    
    # 模拟没有配置的情况
    with patch("yolov8.utils.common.env_config.get_config_manager", return_value=None):
        approval = _upsert_model_rollback_approval(
            project_root=tmp_path,
            release=release,
            observation=observation
        )
        assert approval is not None
        assert approval.required_approvers == 2
        # 验证超时时间大概在当前时间加 2 小时左右
        expire_dt = _parse_time(approval.expires_at)
        now_dt = datetime.now()
        diff = expire_dt - now_dt
        assert abs(diff.total_seconds() - 7200) < 60  # 偏差在 60 秒内

def test_model_rollback_approval_custom_config(tmp_path):
    release = ModelReleaseRecord(
        release_id="rel_456",
        released_at="2026-06-04 12:00:00",
        model_path="yolov8/weights/new.pt",
        previous_model_path="yolov8/weights/old.pt",
        dataset_path="data.yaml"
    )
    
    observation = ModelReleaseObservationRecord(
        observation_id="obs_456",
        release_id="rel_456",
        window_key="w_24h",
        window_label="24小时观察",
        generated_at="2026-06-04 14:00:00",
        release_at="2026-06-04 12:00:00",
        verdict="高风险",
        ticket_id="TICKET-002"
    )
    
    mock_cm = MagicMock()
    mock_cm.get.side_effect = lambda key, default=None: {
        "ops.rollback.required_approvers": 3,
        "ops.rollback.expire_hours": 24.0
    }.get(key, default)
    
    # 模拟有配置的情况
    with patch("yolov8.utils.common.env_config.get_config_manager", return_value=mock_cm):
        approval = _upsert_model_rollback_approval(
            project_root=tmp_path,
            release=release,
            observation=observation
        )
        assert approval is not None
        assert approval.required_approvers == 3
        # 验证超时时间大概在当前时间加 24 小时左右
        expire_dt = _parse_time(approval.expires_at)
        now_dt = datetime.now()
        diff = expire_dt - now_dt
        assert abs(diff.total_seconds() - 24 * 3600) < 60  # 偏差在 60 秒内
