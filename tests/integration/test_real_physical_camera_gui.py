from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import pytest
import torch
from shiboken6 import isValid

from yolov8.gui.main_window.window import MainWindow
from yolov8.utils.common.env_config import get_config_manager


pytestmark = pytest.mark.skipif(
    os.getenv("YOLOV8_RUN_REAL_CAMERA_TESTS") != "1",
    reason="set YOLOV8_RUN_REAL_CAMERA_TESTS=1 to run physical camera acceptance",
)


def _open_camera(index: int):
    capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    try:
        opened = capture.isOpened()
        frame_ok, frame = capture.read() if opened else (False, None)
        return opened, frame_ok, frame
    finally:
        capture.release()


def test_real_physical_camera_cuda_main_window_pipeline(qtbot, monkeypatch):
    camera_index = int(os.getenv("YOLOV8_REAL_CAMERA_INDEX", "0"))
    target_stats = max(1, int(os.getenv("YOLOV8_REAL_CAMERA_TARGET_STATS", "24")))
    min_fps = max(0.0, float(os.getenv("YOLOV8_REAL_CAMERA_MIN_FPS", "1.0")))
    timeout_ms = max(1_000, int(os.getenv("YOLOV8_REAL_CAMERA_TIMEOUT_MS", "60000")))
    stop_timeout_ms = max(
        1_000,
        int(os.getenv("YOLOV8_REAL_CAMERA_STOP_TIMEOUT_MS", "30000")),
    )
    evidence_dir = Path(
        os.getenv("YOLOV8_REAL_CAMERA_EVIDENCE_DIR", "runs/gui_qa")
    )
    project_root = Path(__file__).resolve().parents[2]
    project_config = project_root / "config.yaml"
    monkeypatch.setenv("YOLOV8_CONFIG_PATH", str(project_config))
    monkeypatch.delenv("YOLOV8_CONFIG_DIR", raising=False)
    config = get_config_manager()

    assert torch.cuda.is_available()
    assert Path(config.config_path).resolve() == project_config.resolve()
    assert str(config.get("prediction.device", "")).startswith("cuda")
    opened, frame_ok, probe_frame = _open_camera(camera_index)
    assert opened and frame_ok and probe_frame is not None and probe_frame.size

    window = MainWindow()
    qtbot.addWidget(window)
    window.resize(1440, 900)
    window.show()

    frames: list[object] = []
    stats: list[dict] = []
    statuses: list[str] = []
    errors: list[str] = []
    finished: list[bool] = []
    finished_state: list[tuple[bool, object, object]] = []
    thread = None
    stopped_cleanly = True

    try:
        source_index = window.control_bar._cam_combo.findData(camera_index)
        assert source_index >= 0
        window.control_bar._cam_combo.setCurrentIndex(source_index)
        assert window.control_bar.request_start()
        thread = window._video_thread
        assert thread is not None
        thread.frame_ready.connect(frames.append)
        thread.stats_updated.connect(lambda row: stats.append(dict(row)))
        thread.status_changed.connect(statuses.append)
        thread.error_occurred.connect(errors.append)
        thread.finished.connect(
            lambda: (
                finished.append(True),
                finished_state.append(
                    (thread._running, thread._engine, thread._model)
                ),
            )
        )

        qtbot.waitUntil(
            lambda: bool(errors)
            or (
                len(stats) >= target_stats
                and max(float(row.get("fps", 0.0)) for row in stats) >= min_fps
            ),
            timeout=timeout_ms,
        )

        assert not errors
        assert len(stats) >= target_stats
        assert frames
        assert window.control_bar._running is True
        assert window._layout_manager.home_empty_state.objectName() == "LoadingStatePanel"
        assert window._layout_manager._home_status_badge.text() == "LIVE"
        assert window.control_bar._run_state_chip.text() == "推理中"
        assert window.control_bar._btn_start.text() == "停止"
        assert thread._device.startswith("cuda")
        model_module = getattr(thread._model, "model", None)
        parameter = next(model_module.parameters())
        assert parameter.device.type == "cuda"

        evidence_dir.mkdir(parents=True, exist_ok=True)
        screenshot_path = evidence_dir / "physical_camera_cuda_mainwindow_v1.png"
        assert window.grab().save(str(screenshot_path))
        result = {
            "camera_index": camera_index,
            "initial_frame_shape": list(probe_frame.shape),
            "cuda_device": torch.cuda.get_device_name(0),
            "configured_device": thread._device,
            "model_parameter_device": str(parameter.device),
            "active_model_path": thread.active_model_path,
            "rendered_frames": len(frames),
            "stats_events": len(stats),
            "peak_fps": max(float(row.get("fps", 0.0)) for row in stats),
            "last_stats": stats[-1],
            "control_state": window.control_bar._run_state_chip.text(),
            "control_button": window.control_bar._btn_start.text(),
            "statuses": statuses,
            "errors": errors,
            "screenshot": str(screenshot_path.resolve()),
        }
        (evidence_dir / "physical_camera_cuda_mainwindow_v1.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    finally:
        thread_is_valid = thread is not None and isValid(thread)
        if thread_is_valid and thread.isRunning():
            if window.control_bar._running:
                window.control_bar.request_stop()
            else:
                thread.stop()
            stopped_cleanly = thread.wait(stop_timeout_ms)
        qtbot.wait(50)
        window.close()

    assert stopped_cleanly
    assert thread is not None
    assert finished
    assert finished_state
    assert finished_state[-1] == (False, None, None)
    assert window._video_thread is None
    assert window.control_bar._running is False
    assert window._layout_manager.home_empty_state.objectName() == "EmptyStatePanel"
    assert window._layout_manager._home_status_badge.text() == "READY"
    assert window.control_bar._run_state_chip.text() == "待机"
    assert window.control_bar._btn_start.text() == "开始"

    reopened, reopened_frame_ok, reopened_frame = _open_camera(camera_index)
    assert (
        reopened
        and reopened_frame_ok
        and reopened_frame is not None
        and reopened_frame.size
    )
