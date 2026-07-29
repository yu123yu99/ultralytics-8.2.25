"""Opt-in real PySide6 multi-camera page smoke test."""
from __future__ import annotations

import json
import multiprocessing
import os
import socket
from pathlib import Path

import pytest
import torch

from yolov8.config.config_utils import GUIConfigManager
from yolov8.core.local_rtsp_fixture import (
    LocalRTSPFixture,
    LocalRTSPFixtureConfig,
    resolve_mediamtx_binary,
)
from yolov8.gui.widgets import multi_cam_page as multi_cam_page_module


pytestmark = [
    pytest.mark.integration,
    pytest.mark.slow,
    pytest.mark.skipif(
        os.environ.get("YOLOV8_RUN_MULTICAM_GUI_SMOKE") != "1",
        reason="set YOLOV8_RUN_MULTICAM_GUI_SMOKE=1 to run the real GUI smoke test",
    ),
]


class _SmokeConfig:
    def __init__(self, model_path: Path, rules_path: Path, clip_dir: Path) -> None:
        self._base = GUIConfigManager()
        self._values = {
            "prediction.model_path": str(model_path),
            "prediction.device": 0,
            "prediction.imgsz": 640,
            "prediction.half": False,
            "prediction.conf": 0.25,
            "prediction.iou": 0.45,
            "multi_camera.sources": ["0", "1"],
            "multi_camera.max_sources": 4,
            "multi_camera.iou_threshold": 0.45,
            "multi_camera.frame_skip": 0,
            "multi_camera.startup_timeout_sec": 30.0,
            "multi_camera.startup_manager_grace_sec": 10.0,
            "multi_camera.idle_wait_sec": 0.01,
            "multi_camera.stats_interval_sec": 0.25,
            "multi_camera.online_frame_age_sec": 1.0,
            "multi_camera.thread_stop_timeout_ms": 8000,
            "multi_camera.alert_mute_sec": 1.0,
            "tracking.simple_tracker.iou_threshold": 0.3,
            "tracking.simple_tracker.max_age": 30,
            "tracking.simple_tracker.frame_rate": 8.0,
            "nvr.clip_dir": str(clip_dir),
            "nvr.pre_sec": 0.5,
            "nvr.post_sec": 0.5,
            "nvr.fps": 8,
            "nvr.max_buffer_frames": 24,
            "nvr.worker_join_timeout_sec": 2.0,
            "nvr.sample_interval_sec": 0.05,
            "alert.rules_file": str(rules_path),
            "video.fps": 8.0,
            "inference.rtsp_disconnect_timeout_sec": 1.0,
            "inference.rtsp_backoff_base_sec": 0.25,
            "inference.rtsp_backoff_max_sec": 1.0,
            "inference.rtsp_reconnect_jitter_ratio": 0.0,
            "inference.rtsp_reconnect_check_interval_sec": 0.1,
            "inference.rtsp_startup_timeout_sec": 25.0,
            "inference.rtsp_reconnect_startup_timeout_sec": 25.0,
            "inference.rtsp_reconnect_probe_enabled": True,
            "inference.rtsp_reconnect_probe_timeout_sec": 0.25,
            "inference.rtsp_reconnect_probe_retry_sec": 0.5,
        }

    def get(self, key, default=None):
        if key in self._values:
            return self._values[key]
        return self._base.get(key, default)

    def set(self, key, value):
        self._values[key] = value

    def save(self):
        return None

    def get_model_path(self):
        return self._values["prediction.model_path"]

    def get_prediction_params(self):
        return self._base.get_prediction_params(
            conf=self._values["prediction.conf"],
            iou=self._values["prediction.iou"],
            device=self._values["prediction.device"],
        )


def _unused_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_real_multicam_page_recovers_one_rtsp_channel(
    qtbot,
    monkeypatch,
    tmp_path,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for the real multi-camera GUI smoke test")

    project_root = Path(__file__).resolve().parents[2]
    rules_path = tmp_path / "empty_alert_rules.json"
    rules_path.write_text(json.dumps([], ensure_ascii=False), encoding="utf-8")
    config = _SmokeConfig(
        model_path=project_root / "yolov8" / "yolov8n.pt",
        rules_path=rules_path,
        clip_dir=tmp_path / "clips",
    )
    monkeypatch.setattr(multi_cam_page_module, "GUIConfigManager", lambda: config)
    monkeypatch.setattr(
        multi_cam_page_module.ToastNotification,
        "show_message",
        lambda *_args, **_kwargs: None,
    )

    fixture = LocalRTSPFixture(
        LocalRTSPFixtureConfig(
            mediamtx_bin=resolve_mediamtx_binary(),
            source_image=str(project_root / "data" / "samples" / "bus.jpg"),
            work_dir=str(tmp_path / "rtsp_fixture"),
            port=_unused_tcp_port(),
            stream_count=2,
            fixture_fps=8.0,
            fps_target=8.0,
            publisher_ready_sec=0.5,
        )
    )

    with fixture:
        baseline_children = {child.pid for child in multiprocessing.active_children()}
        page = multi_cam_page_module.MultiCamPage()
        qtbot.addWidget(page)
        page.show()
        page._source_edit.setText("; ".join(fixture.urls))
        page._cam_spin.setValue(2)
        page._start()

        qtbot.waitUntil(
            lambda: set(page._latest_frames) == {0, 1},
            timeout=60_000,
        )
        qtbot.waitUntil(
            lambda: page._last_stats.get("online_cameras") == 2,
            timeout=20_000,
        )
        assert page._thread is not None and page._thread.isRunning()
        assert not page._source_edit.isEnabled()
        assert torch.cuda.memory_allocated() > 0

        fixture.stop_publisher(0)
        qtbot.waitUntil(
            lambda: page._last_stats.get("online_cameras", 2) < 2,
            timeout=20_000,
        )
        fixture.start_publisher(0)
        qtbot.waitUntil(
            lambda: page._last_stats.get("online_cameras") == 2
            and page._last_stats.get("reconnect_count", 0) >= 1
            and 0 in page._latest_frames,
            timeout=30_000,
        )

        page._on_toggle()
        qtbot.waitUntil(lambda: page._thread is None, timeout=15_000)
        assert page._source_edit.isEnabled()
        assert page._btn_run.text() == "开始"
        assert {
            child.pid for child in multiprocessing.active_children()
        } == baseline_children
