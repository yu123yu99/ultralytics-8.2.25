import hashlib
import json
import logging
from pathlib import Path
from unittest.mock import patch

from yolov8.core.workflow import AutoWorkflow
from yolov8.utils.common.filesystem_retry import FilesystemRetrySettings


class _Config:
    def get(self, key, default=None):
        return 0 if key == "workflow.state_ttl_days" else default


def _workflow(state_file):
    workflow = object.__new__(AutoWorkflow)
    workflow.state_file = state_file
    workflow.current_step = "train"
    workflow.completed_steps = ["prepare"]
    workflow.failed_steps = []
    workflow.retry_count = {"train": 1}
    workflow.config = _Config()
    workflow.logger = logging.getLogger("workflow-state-test")
    return workflow


def test_workflow_state_uses_sha256_and_round_trips(tmp_path):
    state_file = tmp_path / "workflow_state.json"
    source = _workflow(state_file)

    assert source.save_state() is True
    payload = json.loads(state_file.read_text(encoding="utf-8"))
    assert len(payload["checksum"]) == 64

    restored = _workflow(state_file)
    restored.current_step = None
    restored.completed_steps = []
    restored.retry_count = {}
    assert restored.load_state() is True
    assert restored.current_step == "train"
    assert restored.completed_steps == ["prepare"]
    assert restored.retry_count == {"train": 1}


def test_workflow_state_accepts_legacy_md5_checksum(tmp_path):
    state_file = tmp_path / "workflow_state.json"
    state = {
        "current_step": "export",
        "completed_steps": ["train"],
        "failed_steps": [],
        "retry_count": {},
        "timestamp": 1.0,
        "version": "1.0",
    }
    serialized = json.dumps(state, sort_keys=True)
    state["checksum"] = hashlib.md5(
        serialized.encode(), usedforsecurity=False
    ).hexdigest()
    state_file.write_text(json.dumps(state), encoding="utf-8")

    restored = _workflow(state_file)

    assert restored.load_state() is True
    assert restored.current_step == "export"


def test_workflow_state_rejects_tampered_payload(tmp_path):
    state_file = tmp_path / "workflow_state.json"
    workflow = _workflow(state_file)
    assert workflow.save_state() is True
    payload = json.loads(state_file.read_text(encoding="utf-8"))
    payload["completed_steps"].append("tampered")
    state_file.write_text(json.dumps(payload), encoding="utf-8")

    restored = _workflow(state_file)

    assert restored.load_state() is False


def test_workflow_state_rejects_malformed_checksum(tmp_path):
    state_file = tmp_path / "workflow_state.json"
    payload = {
        "completed_steps": [],
        "failed_steps": [],
        "retry_count": {},
        "timestamp": 1.0,
        "checksum": "not-a-digest",
    }
    state_file.write_text(json.dumps(payload), encoding="utf-8")

    assert _workflow(state_file).load_state() is False


def test_workflow_state_retries_transient_sharing_conflict(tmp_path):
    state_file = tmp_path / "workflow_state.json"
    workflow = _workflow(state_file)
    workflow._filesystem_retry_settings = FilesystemRetrySettings(2, 0)
    real_replace = Path.replace
    attempts = 0

    def transient_replace(path, destination):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise PermissionError("simulated sharing conflict")
        return real_replace(path, destination)

    with patch.object(Path, "replace", transient_replace):
        assert workflow.save_state() is True

    assert attempts == 2
    assert state_file.is_file()
    assert not list(tmp_path.glob(".tmp_*.tmp"))


def test_workflow_state_preserves_previous_file_on_persistent_conflict(tmp_path):
    state_file = tmp_path / "workflow_state.json"
    state_file.write_text("previous-state", encoding="utf-8")
    workflow = _workflow(state_file)
    workflow._filesystem_retry_settings = FilesystemRetrySettings(2, 0)

    with patch.object(
        Path,
        "replace",
        side_effect=PermissionError("simulated persistent sharing conflict"),
    ):
        assert workflow.save_state() is False

    assert state_file.read_text(encoding="utf-8") == "previous-state"
    assert not list(tmp_path.glob(".tmp_*.tmp"))
