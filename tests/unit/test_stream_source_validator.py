from pathlib import Path

import cv2
import pytest

from yolov8.core import rtsp_stream_manager as manager_module
from yolov8.core import stream_source_validator as validator_module
from yolov8.core.stream_source_validator import (
    classify_stream_source,
    collect_configured_stream_targets,
    validate_stream_source,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_IMAGE = PROJECT_ROOT / "data" / "samples" / "bus.jpg"


class _Config:
    def __init__(self, values: dict[str, object]) -> None:
        self.values = values

    def get(self, key: str, default=None):
        return self.values.get(key, default)


def _make_short_video(tmp_path: Path) -> Path:
    if not SAMPLE_IMAGE.exists():
        pytest.skip("missing sample image for stream validation")
    frame = cv2.imread(str(SAMPLE_IMAGE))
    assert frame is not None
    frame = cv2.resize(frame, (160, 120))
    output = tmp_path / "stream_fixture.mp4"
    writer = cv2.VideoWriter(
        str(output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        8.0,
        (frame.shape[1], frame.shape[0]),
    )
    assert writer.isOpened()
    for _ in range(4):
        writer.write(frame)
    writer.release()
    return output


def test_stream_source_classifier_and_config_target_collection():
    assert classify_stream_source("0") == "camera"
    assert classify_stream_source("rtsp://127.0.0.1/live") == "rtsp"
    assert classify_stream_source("http://127.0.0.1/live") == "network"
    assert classify_stream_source("sample.mp4") == "file"

    targets = collect_configured_stream_targets(
        _Config(
            {
                "hardware_validation.camera_sources": ["0", "1"],
                "hardware_validation.rtsp_urls": "rtsp://a/live, rtsp://b/live",
            }
        )
    )
    assert [target.source for target in targets] == ["0", "1", "rtsp://a/live", "rtsp://b/live"]


def test_validate_stream_source_reads_frames_and_releases_thread(tmp_path):
    source = _make_short_video(tmp_path)
    result = validate_stream_source(
        str(source),
        label="fixture",
        timeout_sec=3.0,
        min_frames=2,
        fps_target=30.0,
    )

    assert result.ok is True
    assert result.frames_seen >= 2
    assert result.error == ""


def test_validate_stream_source_observes_configured_soak_duration(monkeypatch):
    now = {"value": 0.0}

    class FakeManager:
        stopped = False

        def add_stream(self, *_args, **_kwargs):
            pass

        def start_stream(self, _channel_id):
            return True

        def get_status(self):
            return [{"frame_count": 5, "reconnect_count": 0, "error_msg": ""}]

        def stop_stream(self, _channel_id):
            self.stopped = True

    manager = FakeManager()
    monkeypatch.setattr(validator_module.time, "monotonic", lambda: now["value"])
    monkeypatch.setattr(validator_module.time, "sleep", lambda seconds: now.__setitem__("value", now["value"] + seconds))

    result = validate_stream_source(
        "0",
        label="soak",
        timeout_sec=1.0,
        min_frames=1,
        fps_target=30.0,
        soak_sec=0.2,
        manager_factory=lambda: manager,
    )

    assert result.ok is True
    assert result.frames_seen == 5
    assert result.duration_sec >= 0.2
    assert manager.stopped is True


def test_validate_stream_source_reports_broken_source(monkeypatch, tmp_path):
    monkeypatch.setattr(manager_module, "_BACKOFF_BASE_SEC", 0.05)
    monkeypatch.setattr(manager_module, "_BACKOFF_MAX_SEC", 0.05)

    result = validate_stream_source(
        str(tmp_path / "missing.mp4"),
        label="missing",
        timeout_sec=0.2,
        min_frames=1,
        fps_target=30.0,
    )

    assert result.ok is False
    assert result.frames_seen == 0
    assert result.error
    assert result.reconnect_count >= 1


def test_rtsp_capture_uses_configured_timeouts_options_and_buffer(monkeypatch):
    opened = []

    class FakeCapture:
        def __init__(self, args):
            self.args = args
            self.set_calls = []

        def set(self, prop, value):
            self.set_calls.append((prop, value))
            return True

    def fake_video_capture(*args):
        capture = FakeCapture(args)
        opened.append(capture)
        return capture

    monkeypatch.setattr(manager_module.cv2, "CAP_FFMPEG", 700, raising=False)
    monkeypatch.setattr(manager_module.cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC", 701, raising=False)
    monkeypatch.setattr(manager_module.cv2, "CAP_PROP_READ_TIMEOUT_MSEC", 702, raising=False)
    monkeypatch.setattr(manager_module.cv2, "CAP_PROP_BUFFERSIZE", 703, raising=False)
    monkeypatch.setattr(manager_module.cv2, "VideoCapture", fake_video_capture)
    monkeypatch.setenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", "previous_options")

    manager = manager_module.RTSPStreamManager(
        _Config(
            {
                "inference.rtsp_open_timeout_ms": 1234,
                "inference.rtsp_read_timeout_ms": 5678,
                "inference.rtsp_capture_options": "rtsp_transport;tcp",
                "inference.rtsp_buffer_size": 7,
            }
        )
    )

    capture = manager._open_capture("rtsp://127.0.0.1/live", gpu_decode=False)

    assert capture is opened[0]
    assert opened[0].args == (
        "rtsp://127.0.0.1/live",
        700,
        [701, 1234, 702, 5678],
    )
    assert opened[0].set_calls == [(703, 7)]
    assert manager_module.os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] == "previous_options"
