import sys
from types import SimpleNamespace

import numpy as np

from yolov8.gui.widgets.gesture_preview_dialog import (
    GestureCameraPreviewDialog,
    _CameraPreviewWorker,
)


def _preview_config():
    return {
        "dialog_width": 800,
        "dialog_height": 600,
        "minimum_width": 480,
        "minimum_height": 320,
        "frame_width": 640,
        "frame_height": 480,
        "frame_interval_ms": 1,
        "max_read_failures": 2,
        "stop_timeout_ms": 1000,
    }


def test_camera_preview_worker_emits_copied_rgb_frame(monkeypatch):
    worker = _CameraPreviewWorker(2, 640, 480, 1, 2)

    class _Capture:
        released = False

        def set(self, *_args):
            return True

        def isOpened(self):
            return True

        def read(self):
            worker._running = False
            return True, np.zeros((4, 6, 3), dtype=np.uint8)

        def release(self):
            self.released = True

    capture = _Capture()
    fake_cv2 = SimpleNamespace(
        CAP_PROP_FRAME_WIDTH=3,
        CAP_PROP_FRAME_HEIGHT=4,
        COLOR_BGR2RGB=5,
        VideoCapture=lambda index: capture,
        cvtColor=lambda frame, _mode: frame,
    )
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    images = []
    worker.frame_ready.connect(images.append)

    worker.run()

    assert len(images) == 1
    assert images[0].width() == 6
    assert images[0].height() == 4
    assert capture.released is True


def test_camera_preview_worker_reports_open_failure(monkeypatch):
    capture = SimpleNamespace(
        set=lambda *_args: True,
        isOpened=lambda: False,
        release=lambda: None,
    )
    monkeypatch.setitem(
        sys.modules,
        "cv2",
        SimpleNamespace(
            CAP_PROP_FRAME_WIDTH=3,
            CAP_PROP_FRAME_HEIGHT=4,
            VideoCapture=lambda _index: capture,
        ),
    )
    failures = []
    worker = _CameraPreviewWorker(9, 640, 480, 1, 2)
    worker.failed.connect(failures.append)

    worker.run()

    assert failures == ["无法打开摄像头 9"]


def test_preview_dialog_keeps_error_message_visible(qtbot):
    dialog = GestureCameraPreviewDialog(0, _preview_config())
    qtbot.addWidget(dialog)

    dialog._show_error("摄像头断开")

    assert dialog._preview.text() == "摄像头断开"
    assert dialog._status.text() == "预览失败"
