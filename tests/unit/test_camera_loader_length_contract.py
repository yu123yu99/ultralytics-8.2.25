from __future__ import annotations

import numpy as np

from yolov8.core.data import camera_data_loader as core_camera_module
from yolov8.data.loaders import loaders as camera_module


class _Config:
    def __init__(self, values):
        self._values = values

    def get(self, key, default=None):
        return self._values.get(key, default)


class _Capture:
    def __init__(self, *, opened: bool, frame=None):
        self._opened = opened
        self._frame = frame

    def isOpened(self):
        return self._opened

    def read(self):
        if self._frame is None:
            return False, None
        frame = self._frame
        self._frame = None
        return True, frame

    def release(self):
        self._opened = False

    def set(self, *_args):
        return True

    def get(self, *_args):
        return 0.0


def test_core_camera_loader_reconnects_after_initial_open_failure(monkeypatch) -> None:
    frame = np.zeros((8, 12, 3), dtype=np.uint8)
    captures = iter(
        [
            _Capture(opened=False),
            _Capture(opened=True, frame=frame),
        ]
    )
    monkeypatch.setattr(
        core_camera_module.cv2,
        "VideoCapture",
        lambda _device: next(captures),
    )
    loader = core_camera_module.CameraDataLoader(
        0,
        config=_Config(
            {
                "webcam.resolution": [12, 8],
                "webcam.fps": 30,
                "webcam.max_retries": 2,
                "webcam.retry_interval": 0,
            }
        ),
    )

    assert len(loader) == 0
    result = next(loader)
    assert result["raw"] is frame
    assert len(loader) == 1

    loader.release()
    assert loader.is_opened() is False


def test_legacy_camera_loader_len_reports_emitted_frames(monkeypatch) -> None:
    frame = np.ones((4, 6, 3), dtype=np.uint8)
    capture = _Capture(opened=True, frame=frame)
    monkeypatch.setattr(
        camera_module.cv2,
        "VideoCapture",
        lambda _device: capture,
    )
    loader = camera_module.CameraLoader(
        _Config(
            {
                "webcam.device": 0,
                "webcam.max_retries": 1,
                "webcam.retry_interval": 0,
                "webcam.resolution": [6, 4],
            }
        )
    )

    assert len(loader) == 0
    assert next(loader)["raw"] is frame
    assert len(loader) == 1
    loader.release()
