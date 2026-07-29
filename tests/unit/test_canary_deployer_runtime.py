from __future__ import annotations

import os
import threading
from pathlib import Path

import pytest
import yaml

from yolov8.deployment import canary_deployer as module
from yolov8.deployment.canary_deployer import (
    CanaryDecision,
    CanaryDeployer,
    CanaryStatus,
)


class DictConfig:
    def __init__(self, values=None) -> None:
        self.values = values or {}

    def get(self, key, default=None):
        return self.values.get(key, default)


def _config(**overrides) -> DictConfig:
    values = {
        "canary.traffic_pct": 10.0,
        "canary.eval_window_frames": 10,
        "canary.eval_window_sec": 60.0,
        "canary.min_conf_delta": -2.0,
        "canary.auto_promote": False,
        "canary.auto_rollback": False,
        "canary.watcher_poll_sec": 0.01,
        "canary.shutdown_timeout_sec": 1.0,
    }
    values.update(overrides)
    return DictConfig(values)


def _models(tmp_path: Path) -> tuple[Path, Path]:
    stable = tmp_path / "stable.pt"
    canary = tmp_path / "canary.pt"
    stable.write_bytes(b"stable-model")
    canary.write_bytes(b"canary-model")
    return stable, canary


def test_start_validates_both_model_files_and_session_id(tmp_path) -> None:
    stable, canary = _models(tmp_path)
    deployer = CanaryDeployer(_config())

    assert deployer.start_canary(tmp_path / "missing.pt", canary) is False
    assert deployer.start_canary(stable, tmp_path / "missing.pt") is False

    empty = tmp_path / "empty.pt"
    empty.touch()
    assert deployer.start_canary(empty, canary) is False
    assert deployer.start_canary(stable, empty) is False

    directory = tmp_path / "directory.pt"
    directory.mkdir()
    assert deployer.start_canary(directory, canary) is False
    assert deployer.start_canary(stable, directory) is False
    assert deployer.start_canary(stable, stable) is False
    assert deployer.start_canary(stable, canary, session_id="") is False
    assert deployer.start_canary(stable, canary, session_id="bad\nid") is False


def test_start_rejects_symlink_model_when_supported(
    tmp_path,
    monkeypatch,
) -> None:
    stable, canary = _models(tmp_path)
    link = tmp_path / "canary-link.pt"
    try:
        os.symlink(canary, link)
    except OSError:
        link.write_bytes(canary.read_bytes())
        path_type = type(link)
        original_is_symlink = path_type.is_symlink
        monkeypatch.setattr(
            path_type,
            "is_symlink",
            lambda path: path == link or original_is_symlink(path),
        )

    assert CanaryDeployer(_config()).start_canary(stable, link) is False


def test_auto_session_ids_are_unique_and_stale_token_cannot_end_new_session(
    tmp_path,
) -> None:
    stable, canary = _models(tmp_path)
    deployer = CanaryDeployer(_config())
    assert deployer.start_canary(stable, canary)
    first_id = deployer.get_status()["session_id"]
    first_token = deployer._session_token
    assert deployer.force_conclude(CanaryDecision.ROLLBACK) is not None

    assert deployer.start_canary(stable, canary)
    second_id = deployer.get_status()["session_id"]
    assert first_id != second_id
    assert (
        deployer._conclude(
            CanaryDecision.PROMOTE,
            "stale watcher",
            expected_session_token=first_token,
        )
        is None
    )
    assert deployer.get_status()["status"] == CanaryStatus.RUNNING.value
    assert deployer.get_status()["session_id"] == second_id
    assert deployer.shutdown()


def test_confidence_samples_must_be_finite_probabilities(tmp_path) -> None:
    stable, canary = _models(tmp_path)
    deployer = CanaryDeployer(_config())
    assert deployer.start_canary(stable, canary)

    for invalid in (-0.01, 1.01, float("nan"), float("inf"), "bad"):
        deployer.record_frame(invalid, invalid)
    deployer.record_frame(0.8, 0.82)

    status = deployer.get_status()
    assert status["stable_frames"] == 1
    assert status["canary_frames"] == 1
    assert status["stable_conf"] == 0.8
    assert status["canary_conf"] == 0.82
    assert deployer.shutdown()


def test_canary_routing_is_spread_across_a_hundred_frames(tmp_path) -> None:
    stable, canary = _models(tmp_path)
    deployer = CanaryDeployer(_config(**{"canary.traffic_pct": 10.0}))
    assert deployer.start_canary(stable, canary)

    routed_indices = []
    for frame_index in range(100):
        routed = deployer.should_use_canary()
        if routed:
            routed_indices.append(frame_index)
        deployer.record_frame(0.8, 0.8 if routed else None)

    assert len(routed_indices) == 10
    assert routed_indices != list(range(10))
    assert deployer.shutdown()


def test_tracker_window_matches_configured_evaluation_window(tmp_path) -> None:
    stable, canary = _models(tmp_path)
    deployer = CanaryDeployer(_config(**{"canary.eval_window_frames": 3}))
    assert deployer.start_canary(stable, canary)

    for confidence in (0.1, 0.4, 0.7, 1.0):
        deployer.record_frame(confidence, confidence)

    status = deployer.get_status()
    assert status["stable_frames"] == 4
    assert status["canary_frames"] == 4
    assert status["stable_conf"] == pytest.approx(0.7)
    assert status["canary_conf"] == pytest.approx(0.7)
    assert deployer.shutdown()


def test_watcher_concludes_promptly_and_shutdown_joins_thread(tmp_path) -> None:
    stable, canary = _models(tmp_path)
    callback_event = threading.Event()
    reports = []
    deployer = CanaryDeployer(_config(**{"canary.eval_window_frames": 1}))

    def capture(report):
        reports.append(report)
        callback_event.set()

    deployer.on_decision(capture)
    deployer.on_decision(capture)
    assert deployer.start_canary(stable, canary)
    deployer.record_frame(0.8, 0.82)

    assert callback_event.wait(2.0)
    assert len(reports) == 1
    assert reports[0].decision is CanaryDecision.PROMOTE
    assert deployer.shutdown()
    assert deployer._watcher_thread is None


def test_successful_promotion_atomically_replaces_stable_model(tmp_path) -> None:
    stable, canary = _models(tmp_path)
    deployer = CanaryDeployer(_config(**{"canary.auto_promote": True}))
    assert deployer.start_canary(stable, canary)
    deployer.record_frame(0.8, 0.9)

    report = deployer.force_conclude(CanaryDecision.PROMOTE, "passed")

    assert report is not None
    assert report.decision is CanaryDecision.PROMOTE
    assert report.action == "promote"
    assert report.action_succeeded is True
    assert report.action_error is None
    assert stable.read_bytes() == b"canary-model"
    assert list(tmp_path.glob(".stable.pt.canary-staging-*")) == []
    assert deployer.shutdown()


def test_failed_promotion_reports_rollback_and_preserves_stable_model(
    tmp_path, monkeypatch
) -> None:
    stable, canary = _models(tmp_path)
    deployer = CanaryDeployer(_config(**{"canary.auto_promote": True}))
    assert deployer.start_canary(stable, canary)

    def fail_replace(_source, _destination):
        raise OSError("injected replace failure")

    monkeypatch.setattr(module.os, "replace", fail_replace)
    report = deployer.force_conclude(CanaryDecision.PROMOTE, "passed")

    assert report is not None
    assert report.decision is CanaryDecision.ROLLBACK
    assert report.action == "promote"
    assert report.action_succeeded is False
    assert "injected replace failure" in (report.action_error or "")
    assert "稳定模型保持不变" in report.reason
    assert stable.read_bytes() == b"stable-model"
    assert list(tmp_path.glob(".stable.pt.canary-staging-*")) == []
    assert deployer.shutdown()


def test_new_session_is_blocked_while_promotion_action_is_running(
    tmp_path, monkeypatch
) -> None:
    stable, canary = _models(tmp_path)
    second_canary = tmp_path / "second.pt"
    second_canary.write_bytes(b"second-model")
    deployer = CanaryDeployer(_config(**{"canary.auto_promote": True}))
    assert deployer.start_canary(stable, canary)
    original_promote = deployer._do_promote
    nested_results = []

    def observed_promote(report):
        nested_results.append(
            deployer.start_canary(stable, second_canary, session_id="nested")
        )
        original_promote(report)

    monkeypatch.setattr(deployer, "_do_promote", observed_promote)
    report = deployer.force_conclude(CanaryDecision.PROMOTE, "passed")

    assert report is not None
    assert nested_results == [False]
    assert deployer.get_status()["session_id"] != "nested"
    assert deployer.shutdown()


def test_force_conclude_requires_a_final_enum_decision(tmp_path) -> None:
    stable, canary = _models(tmp_path)
    deployer = CanaryDeployer(_config())

    with pytest.raises(ValueError, match="CanaryDecision"):
        deployer.force_conclude("promote")

    assert deployer.start_canary(stable, canary)
    with pytest.raises(ValueError, match="PROMOTE or ROLLBACK"):
        deployer.force_conclude(CanaryDecision.PENDING)
    assert deployer.shutdown()


def test_all_shipped_configs_define_canary_thread_limits() -> None:
    root = Path(__file__).resolve().parents[2]
    expected = {
        "watcher_poll_sec": 0.25,
        "shutdown_timeout_sec": 5.0,
    }
    for relative in (
        "config.example.yaml",
        "config.yaml",
        "yolov8/config.yaml",
        "yolov8/config/default_config.yaml",
    ):
        payload = yaml.safe_load((root / relative).read_text(encoding="utf-8"))
        section = payload["canary"]
        assert {key: section[key] for key in expected} == expected
