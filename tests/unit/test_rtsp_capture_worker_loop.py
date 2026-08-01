from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from yolov8.core.rtsp_capture_process import RTSPCaptureProcess
from yolov8.core import rtsp_capture_worker as worker_module
from yolov8.core.rtsp_stream_manager import RTSPStreamManager


def test_capture_process_forwards_local_video_loop_flag() -> None:
    process = RTSPCaptureProcess(
        source="fixture.mp4",
        shm_name="fixture_shm",
        shm_size=1024,
        fps_target=30.0,
        gpu_decode=False,
        static_image=False,
        loop_local_video=True,
        open_timeout_ms=1000,
        read_timeout_ms=1000,
        capture_options="",
        buffer_size=2,
    )

    assert "--loop-local-video" in process._command


def test_stream_manager_reads_local_video_loop_setting() -> None:
    class Config:
        @staticmethod
        def get(key, default=None):
            if key == "inference.rtsp_loop_local_video":
                return True
            return default

    manager = RTSPStreamManager(cfg=Config(), namespace="loop-setting")

    assert manager.rtsp_loop_local_video is True


def test_capture_worker_rewinds_local_video_at_end(monkeypatch) -> None:
    frame = np.zeros((2, 2, 3), dtype=np.uint8)

    class SharedMemory:
        def __init__(self, **_kwargs):
            self.buf = bytearray(4096)

        def close(self):
            return None

    class Capture:
        def __init__(self):
            self.read_count = 0
            self.rewound = False

        def isOpened(self):
            return True

        def get(self, _key):
            return 30.0

        def read(self):
            self.read_count += 1
            return (True, frame) if self.read_count == 1 else (False, None)

        def set(self, key, value):
            assert key == worker_module.cv2.CAP_PROP_POS_FRAMES
            assert value == 0
            self.rewound = True

        def release(self):
            return None

    capture = Capture()
    writes = []
    monkeypatch.setattr(worker_module, "SharedMemory", SharedMemory)
    monkeypatch.setattr(
        worker_module, "_detach_from_resource_tracker", lambda _shm: None
    )
    monkeypatch.setattr(worker_module, "_open_capture", lambda _args: capture)
    monkeypatch.setattr(
        worker_module,
        "write_shm_frame",
        lambda _buffer, frame_id, _frame: writes.append(frame_id),
    )
    args = SimpleNamespace(
        shm_name="fixture_shm",
        source="fixture.mp4",
        fps_target=30.0,
        loop_local_video=True,
        static_image=False,
    )

    result = worker_module.run_capture_worker(args)

    assert result == 0
    assert writes == [1]
    assert capture.rewound is True
