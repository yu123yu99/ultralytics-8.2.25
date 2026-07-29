from datetime import datetime
from pathlib import Path
from queue import Empty

from yolov8.gui.core import video_recorder as recorder_module


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class _FixedDatetime(datetime):
    @classmethod
    def now(cls):
        return cls(2026, 7, 8, 15, 30, 45)


class _PathHelper:
    def __init__(self, video_dir: Path) -> None:
        self.video_dir = video_dir

    def get_video_output_dir(self, create=False):
        if create:
            self.video_dir.mkdir(parents=True, exist_ok=True)
        return self.video_dir


class _FakeVideoWriter:
    calls = []
    fourcc_calls = []

    @staticmethod
    def fourcc(*chars):
        _FakeVideoWriter.fourcc_calls.append(chars)
        return 4242

    def __init__(self, path, fourcc, fps, size) -> None:
        self.path = path
        self.fourcc = fourcc
        self.fps = fps
        self.size = size
        self.released = False
        _FakeVideoWriter.calls.append(self)

    def isOpened(self):
        return True

    def release(self):
        self.released = True

    def write(self, _frame):
        return None


class _FakeThread:
    last = None

    def __init__(self, target, daemon=False, name="") -> None:
        self.target = target
        self.daemon = daemon
        self.name = name
        self.started = False
        self.join_timeouts = []
        _FakeThread.last = self

    def start(self):
        self.started = True

    def join(self, timeout=None):
        self.join_timeouts.append(timeout)


class _EmptyQueue:
    def __init__(self) -> None:
        self.timeouts = []

    def get(self, timeout=None):
        self.timeouts.append(timeout)
        raise Empty()


def _patch_recorder_defaults(monkeypatch):
    string_values = {
        "video_recorder.file_prefix": "clip_",
        "video_recorder.timestamp_format": "%Y-%m-%d_%H-%M",
        "video_recorder.extension": "avi",
        "video_recorder.fourcc": "MJPG",
    }
    int_values = {
        "video_recorder.queue_size": 3,
        "video_recorder.default_width": 640,
        "video_recorder.default_height": 360,
    }
    float_values = {
        "video_recorder.default_fps": 12.5,
        "video_recorder.writer_join_timeout_sec": 0.75,
        "video_recorder.frame_wait_timeout_sec": 0.25,
    }
    monkeypatch.setattr(
        recorder_module,
        "get_gui_default",
        lambda key: string_values[key],
        raising=False,
    )
    monkeypatch.setattr(
        recorder_module,
        "get_gui_int_default",
        lambda key: int_values[key],
        raising=False,
    )
    monkeypatch.setattr(
        recorder_module,
        "get_gui_float_default",
        lambda key: float_values[key],
        raising=False,
    )


def test_video_recorder_uses_configured_output_defaults(monkeypatch, tmp_path):
    _patch_recorder_defaults(monkeypatch)
    _FakeVideoWriter.calls = []
    _FakeVideoWriter.fourcc_calls = []
    _FakeThread.last = None
    monkeypatch.setattr(recorder_module, "datetime", _FixedDatetime)
    monkeypatch.setattr(recorder_module.cv2, "VideoWriter", _FakeVideoWriter)
    monkeypatch.setattr(recorder_module.threading, "Thread", _FakeThread)
    monkeypatch.setattr(
        recorder_module,
        "get_path_helper",
        lambda: _PathHelper(tmp_path / "videos"),
    )

    started = []
    recorder = recorder_module.VideoRecorder()
    recorder.recording_started.connect(started.append)

    assert recorder._queue.maxsize == 3
    assert recorder.start_recording() is True

    expected = tmp_path / "videos" / "clip_2026-07-08_15-30.avi"
    assert started == [str(expected)]
    assert recorder.is_recording is True
    assert _FakeVideoWriter.fourcc_calls == [("M", "J", "P", "G")]
    assert len(_FakeVideoWriter.calls) == 1
    writer = _FakeVideoWriter.calls[0]
    assert (writer.path, writer.fourcc, writer.fps, writer.size) == (
        str(expected),
        4242,
        12.5,
        (640, 360),
    )
    assert _FakeThread.last is not None
    assert _FakeThread.last.started is True
    assert _FakeThread.last.daemon is True
    assert _FakeThread.last.name == "VideoWriteThread"

    recorder.stop_recording()

    assert _FakeThread.last.join_timeouts == [0.75]
    assert writer.released is True


def test_video_recorder_write_loop_uses_configured_wait_timeout(monkeypatch):
    _patch_recorder_defaults(monkeypatch)
    recorder = recorder_module.VideoRecorder()
    queue = _EmptyQueue()
    recorder._queue = queue
    recorder._recording = False

    recorder._write_loop()

    assert queue.timeouts == [0.25]


def test_video_recorder_source_avoids_magic_output_defaults():
    source = (PROJECT_ROOT / "yolov8" / "gui" / "core" / "video_recorder.py").read_text(
        encoding="utf-8"
    )
    assert "Queue(maxsize=64)" not in source
    assert 'strftime("%Y%m%d_%H%M%S")' not in source
    assert 'f"inference_{ts}.mp4"' not in source
    assert '*"mp4v"' not in source
    assert "timeout=5" not in source
    assert "timeout=2.0" not in source
    assert "fps: float = 25.0" not in source
