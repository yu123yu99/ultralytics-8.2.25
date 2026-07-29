"""Opt-in GPU acceptance test for live GUI model switching."""

from __future__ import annotations

import gc
import json
import os
import time
from itertools import pairwise
from pathlib import Path

import pytest

from yolov8.apps.audit_logger import AuditLogger
from yolov8.apps.hardware_watchdog import HardwareWatchdog
from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.core.model_switch_audit import MODEL_SWITCH_EVENT_TYPE
from yolov8.gui.core.video_thread import VideoThread
from yolov8.gui.main_window.window_inference_runtime import WindowInferenceRuntimeMixin
from yolov8.utils.yolo_model_cache import clear_cached_yolo_model


pytestmark = [
    pytest.mark.integration,
    pytest.mark.slow,
    pytest.mark.skipif(
        os.environ.get("YOLOV8_RUN_REAL_MODEL_TESTS") != "1",
        reason="set YOLOV8_RUN_REAL_MODEL_TESTS=1 to run real model acceptance",
    ),
]


class _RuntimeConfig:
    def __init__(self, initial_model: str):
        self._base = GUIConfigManager()
        self._model_path = initial_model
        self._overrides = {
            "prediction.device": 0,
            "prediction.imgsz": 640,
            "prediction.half": False,
            "video.frame_skip": 0,
            "video.max_fps": 30,
            "webcam.max_retries": 3,
            "webcam.retry_interval": 0.05,
        }

    def get(self, key: str, default=None):
        if key == "prediction.model_path":
            return self._model_path
        if key in self._overrides:
            return self._overrides[key]
        return self._base.get(key, default)

    def get_model_path(self, default: str = "") -> str:
        return self._model_path or default

    def set_model_path(self, model_path: str) -> None:
        self._model_path = str(model_path)

    def save(self) -> None:
        return None


class _ControlBar:
    def __init__(self):
        self.switching_states: list[tuple[bool, str | None]] = []

    def set_model_switching(self, active: bool, model_path: str | None = None) -> None:
        self.switching_states.append((active, model_path))

    def refresh_model_list(self, *, preferred_model_path: str | None = None) -> None:
        return None


class _LogCard:
    def __init__(self):
        self.messages: list[tuple[str, str]] = []

    def append(self, message: str, level: str = "INFO") -> None:
        self.messages.append((message, level))


class _RuntimeHarness(WindowInferenceRuntimeMixin):
    def __init__(self, thread: VideoThread, config: _RuntimeConfig):
        self._video_thread = thread
        self._config = config
        self.control_bar = _ControlBar()
        self._layout_manager = type("_Layout", (), {"log_card": _LogCard()})()

    def _show_runtime_toast(self, message: str, level: str, toast_name: str) -> None:
        return None


def _cuda_allocated_mb() -> float:
    import torch

    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.memory_allocated() / (1024**2)


def _require_acceptance_assets(project_root: Path) -> tuple[Path, Path, Path]:
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    initial_model = project_root / "yolov8" / "weights" / "yolov8n.pt"
    target_model = project_root / "yolov8" / "weights" / "yolo26n.pt"
    video_path = project_root / "data" / "samples" / "bus.mp4"
    for path in (initial_model, target_model, video_path):
        if not path.is_file():
            pytest.skip(f"real model acceptance asset is missing: {path}")
    return initial_model, target_model, video_path


def test_real_video_model_hot_switch_failure_recovery_and_audit(qtbot, tmp_path):
    project_root = Path(__file__).resolve().parents[2]
    initial_model, target_model, video_path = _require_acceptance_assets(project_root)
    broken_model = tmp_path / "broken.pt"
    broken_model.write_bytes(b"not a valid checkpoint")

    clear_cached_yolo_model()
    config = _RuntimeConfig(str(initial_model))
    config._overrides.update(
        {
            "inference.model_cache_enabled": True,
            "inference.model_cache_max_entries": 2,
            "inference.clear_cuda_cache_on_release": True,
        }
    )
    audit = AuditLogger(db_path=str(tmp_path / "audit.db"), cfg=config)
    previous_audit = AuditLogger._instance
    AuditLogger._instance = audit

    thread = VideoThread()
    thread._config = config
    thread.set_source(str(video_path))
    harness = _RuntimeHarness(thread, config)

    stats: list[dict] = []
    frame_times: list[float] = []
    successes: list[str] = []
    failures: list[tuple[str, str, str]] = []
    errors: list[str] = []

    thread.stats_updated.connect(lambda value: stats.append(dict(value)))
    thread.frame_ready.connect(lambda _frame: frame_times.append(time.perf_counter()))
    thread.error_occurred.connect(errors.append)
    thread.model_reload_succeeded.connect(successes.append)
    thread.model_reload_succeeded.connect(harness._on_runtime_model_reload_succeeded)
    thread.model_reload_failed.connect(
        lambda requested, restored, error: failures.append((requested, restored, error))
    )
    thread.model_reload_failed.connect(harness._on_runtime_model_reload_failed)

    metrics: dict[str, float | int | str] = {}
    metrics["baseline_vram_mb"] = round(_cuda_allocated_mb(), 2)
    try:
        thread.start()
        qtbot.waitUntil(
            lambda: len(stats) >= 2 and len(frame_times) >= 2,
            timeout=60_000,
        )
        assert thread.active_model_path == str(initial_model)
        assert stats[-1]["count"] > 0
        metrics["initial_vram_mb"] = round(_cuda_allocated_mb(), 2)

        frames_before_success = len(frame_times)
        stats_before_success = stats[-1]["frame_idx"]
        switch_started = time.perf_counter()
        harness._request_runtime_model_reload(str(target_model), str(initial_model))
        qtbot.waitUntil(lambda: successes == [str(target_model)], timeout=60_000)
        metrics["successful_switch_ms"] = round(
            (time.perf_counter() - switch_started) * 1000,
            2,
        )
        qtbot.waitUntil(
            lambda: len(frame_times) > frames_before_success
            and stats[-1]["frame_idx"] > stats_before_success,
            timeout=30_000,
        )
        assert thread.active_model_path == str(target_model)
        metrics["target_vram_mb"] = round(_cuda_allocated_mb(), 2)

        frames_before_failure = len(frame_times)
        stats_before_failure = stats[-1]["frame_idx"]
        failure_started = time.perf_counter()
        harness._request_runtime_model_reload(str(broken_model), str(target_model))
        qtbot.waitUntil(lambda: len(failures) == 1, timeout=60_000)
        metrics["failed_switch_recovery_ms"] = round(
            (time.perf_counter() - failure_started) * 1000,
            2,
        )
        qtbot.waitUntil(
            lambda: len(frame_times) > frames_before_failure
            and stats[-1]["frame_idx"] > stats_before_failure,
            timeout=30_000,
        )
        requested, restored, failure_error = failures[0]
        assert requested == str(broken_model)
        assert restored == str(target_model)
        assert failure_error
        assert thread.active_model_path == str(target_model)
        assert config.get_model_path() == str(target_model)
        metrics["recovered_vram_mb"] = round(_cuda_allocated_mb(), 2)
        assert metrics["recovered_vram_mb"] <= metrics["target_vram_mb"] + 256
        assert not errors
    finally:
        thread.stop()
        thread.wait(30_000)
        HardwareWatchdog.shutdown_instance()
        audit.close()
        AuditLogger._instance = previous_audit

    assert not thread.isRunning()
    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass
    metrics["after_release_vram_mb"] = round(_cuda_allocated_mb(), 2)
    assert metrics["after_release_vram_mb"] <= metrics["baseline_vram_mb"] + 32
    assert len(stats) >= 4
    assert len(frame_times) >= 4
    assert all(
        current["frame_idx"] > previous["frame_idx"]
        for previous, current in pairwise(stats)
    )

    rows = audit.query_ops_events(0, time.time() + 1, event_type=MODEL_SWITCH_EVENT_TYPE)
    payloads = [json.loads(row["payload"]) for row in reversed(rows)]
    statuses = [payload["status"] for payload in payloads]
    assert statuses == ["requested", "succeeded", "requested", "failed"]
    assert payloads[0]["operation_id"] == payloads[1]["operation_id"]
    assert payloads[2]["operation_id"] == payloads[3]["operation_id"]
    assert payloads[3]["restored_model"] == str(target_model)
    assert payloads[3]["error"]
    assert audit.verify_ledger_integrity() is True

    if len(frame_times) > 1:
        metrics["max_frame_interval_ms"] = round(
            max(current - previous for previous, current in pairwise(frame_times))
            * 1000,
            2,
        )
    metrics["stats_frames"] = len(stats)
    metrics["rendered_frames"] = len(frame_times)
    print(json.dumps(metrics, ensure_ascii=False, sort_keys=True))

    clear_cached_yolo_model()
    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass
