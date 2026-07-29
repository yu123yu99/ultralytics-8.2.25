from pathlib import Path
import math
import struct

import cv2
import numpy as np
import pytest

from yolov8.core import rtsp_stream_manager as manager_module
from yolov8.core import stream_source_validator as validator_module
from yolov8.core.stream_source_validator import (
    classify_stream_source,
    collect_configured_stream_targets,
    validate_stream_source,
    validate_stream_parameters,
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
    assert classify_stream_source("rtmp://127.0.0.1/live") == "network"
    assert classify_stream_source("rtmps://127.0.0.1/live") == "network"
    assert classify_stream_source("srt://127.0.0.1:9000") == "network"
    assert classify_stream_source("udp://127.0.0.1:9000") == "network"
    assert classify_stream_source("tcp://127.0.0.1:9000") == "network"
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
            return None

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


def test_validate_stream_source_honors_explicit_maximum_timeout(monkeypatch):
    now = {"value": 0.0}

    class FakeManager:
        rtsp_startup_timeout_sec = 0.3

        def add_stream(self, *_args, **_kwargs):
            return None

        def start_stream(self, _channel_id):
            return True

        def get_status(self):
            return [{"frame_count": 0, "reconnect_count": 0, "error_msg": ""}]

        def stop_stream(self, _channel_id):
            return None

    monkeypatch.setattr(validator_module.time, "monotonic", lambda: now["value"])
    monkeypatch.setattr(
        validator_module.time,
        "sleep",
        lambda seconds: now.__setitem__("value", now["value"] + seconds),
    )

    result = validate_stream_source(
        "rtsp://127.0.0.1/live",
        timeout_sec=0.1,
        min_frames=1,
        fps_target=15.0,
        manager_factory=FakeManager,
    )

    assert result.ok is False
    assert 0.1 <= result.duration_sec < 0.3


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (
            {"timeout_sec": 0, "min_frames": 1, "fps_target": 15, "soak_sec": 0},
            "timeout_sec",
        ),
        (
            {"timeout_sec": 1, "min_frames": 0, "fps_target": 15, "soak_sec": 0},
            "min_frames",
        ),
        (
            {"timeout_sec": 1, "min_frames": 1, "fps_target": 0, "soak_sec": 0},
            "fps_target",
        ),
        (
            {"timeout_sec": 1, "min_frames": 1, "fps_target": 15, "soak_sec": -1},
            "soak_sec",
        ),
        (
            {"timeout_sec": 1, "min_frames": 1, "fps_target": 15, "soak_sec": 2},
            "soak_sec",
        ),
    ],
)
def test_validate_stream_parameters_rejects_invalid_values(kwargs, message):
    with pytest.raises(ValueError, match=message):
        validate_stream_parameters(**kwargs)


def test_validate_stream_source_reports_broken_source(monkeypatch, tmp_path):
    monkeypatch.setattr(manager_module, "_BACKOFF_BASE_SEC", 0.05)
    monkeypatch.setattr(manager_module, "_BACKOFF_MAX_SEC", 0.05)

    result = validate_stream_source(
        str(tmp_path / "missing.mp4"),
        label="missing",
        timeout_sec=0.8,
        min_frames=1,
        fps_target=30.0,
    )

    assert result.ok is False
    assert result.frames_seen == 0
    assert "本地源文件不存在" in result.error
    assert result.reconnect_count == 0


def test_validate_stream_source_rejects_disguised_invalid_video(tmp_path):
    source = tmp_path / "invalid.mp4"
    source.write_text("<!doctype html><title>not a video</title>", encoding="utf-8")

    result = validate_stream_source(
        str(source),
        label="invalid",
        timeout_sec=3.0,
        min_frames=1,
        fps_target=30.0,
    )

    assert result.ok is False
    assert result.frames_seen == 0
    assert "无法打开或格式无效" in result.error or "无法解码首帧" in result.error
    assert result.reconnect_count == 0
    assert result.duration_sec < 1.0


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


def test_rtsp_manager_retains_implicitly_loaded_unified_config(monkeypatch):
    config = _Config(
        {
            "inference.rtsp_buffer_size": 9,
            "inference.rtsp_open_timeout_ms": 4321,
            "inference.startup_timeout_sec": 27.5,
        }
    )
    monkeypatch.setattr(manager_module, "_load_unified_config", lambda: config)

    manager = manager_module.RTSPStreamManager()

    assert manager._cfg is config
    assert manager._capture_buffer_size() == 9
    assert manager._get_config_value("inference.rtsp_open_timeout_ms", 0) == 4321
    assert manager.rtsp_startup_timeout_sec == 27.5


def test_rtsp_manager_rejects_duplicate_channel_without_replacing_original():
    manager = manager_module.RTSPStreamManager(_Config({}))
    original = manager.add_stream("camera", "rtsp://127.0.0.1/original")

    with pytest.raises(ValueError, match="通道 ID 已存在"):
        manager.add_stream("camera", "rtsp://127.0.0.1/replacement")

    assert manager.get_all_channels()["camera"] is original
    assert original.source == "rtsp://127.0.0.1/original"


def test_shared_frame_protocol_rejects_in_progress_header():
    frame = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
    storage = bytearray(manager_module._SHM_HEADER_SIZE + frame.nbytes)
    manager_module._write_shm_frame(storage, 1, frame)

    header = manager_module._read_shm_header(storage)
    assert header is not None
    assert header[:4] == (1, 3, 4, 3)

    class _SharedMemory:
        buf = memoryview(storage)

    stream = manager_module.StreamInfo(channel_id="fixture", source="fixture.mp4")
    stream.is_running = True
    stream.session_id = "session-a"
    stream._shm_obj = _SharedMemory()
    assert np.array_equal(stream.get_latest_frame(), frame)
    packet = stream.get_latest_packet()
    assert packet is not None
    assert np.array_equal(packet[0], frame)
    assert packet[1:3] == ("session-a", 1)
    assert packet[3] > 0.0

    struct.pack_into(manager_module._SHM_SEQUENCE_FORMAT, storage, 0, 3)
    assert manager_module._read_shm_header(storage) is None
    assert stream.get_latest_frame() is None


def test_rtsp_manager_namespaces_isolate_shared_memory_names():
    first = manager_module.RTSPStreamManager()
    second = manager_module.RTSPStreamManager()

    assert first._shared_memory_name("camera") != second._shared_memory_name("camera")

    deterministic = manager_module.RTSPStreamManager(namespace="fixture")
    common_prefix = "camera_" + "x" * 80
    assert deterministic._shared_memory_name(common_prefix + "a") != (
        deterministic._shared_memory_name(common_prefix + "b")
    )


def test_reconnect_backoff_uses_config_and_stable_reset_preserves_total(monkeypatch):
    manager = manager_module.RTSPStreamManager(
        _Config(
            {
                "inference.rtsp_backoff_base_sec": 0.25,
                "inference.rtsp_backoff_max_sec": 0.5,
                "inference.rtsp_reconnect_exp_base": 2.0,
                "inference.rtsp_reconnect_jitter_ratio": 0.0,
            }
        )
    )
    monkeypatch.setattr(manager_module.random, "uniform", lambda *_args: 0.0)

    assert manager._reconnect_delay(1) == pytest.approx(0.25)
    assert manager._reconnect_delay(2) == pytest.approx(0.5)
    assert manager._reconnect_delay(8) == pytest.approx(0.5)

    info = manager.add_stream("network", "rtsp://127.0.0.1/live")
    info.reconnect_count = 7
    info._consecutive_reconnects = 3
    info.retry_in_sec = 0.5
    info.error_msg = "disconnected"
    manager._mark_stream_healthy(info)

    assert info.reconnect_count == 7
    assert info._consecutive_reconnects == 0
    assert info.retry_in_sec == 0.0
    assert info.error_msg == ""


def test_local_video_capture_interval_uses_media_timeline():
    class _Capture:
        def get(self, prop):
            assert prop == cv2.CAP_PROP_FPS
            return 24.0

    assert manager_module._capture_interval(_Capture(), "fixture.mp4", 30.0) == pytest.approx(
        1.0 / 24.0
    )
    assert manager_module._capture_interval(_Capture(), "0", 30.0) == pytest.approx(
        1.0 / 30.0
    )


def test_cumulative_capture_deadline_does_not_accumulate_windows_sleep_rounding():
    interval = 1.0 / 30.0
    timer_quantum = 1.0 / 64.0
    now = 0.0
    deadline = 0.0
    for _ in range(300):
        deadline = manager_module._advance_capture_deadline(deadline, interval, now)
        requested_sleep = max(deadline - now, 0.0)
        now += math.ceil(requested_sleep / timer_quantum) * timer_quantum

    assert now == pytest.approx(10.0, abs=timer_quantum)


def test_broken_stream_enters_restartable_reconnect_state(monkeypatch):
    class _DeadProcess:
        @staticmethod
        def is_alive():
            return False

    manager = manager_module.RTSPStreamManager()
    info = manager.add_stream("network", "rtsp://127.0.0.1/live")
    info.is_running = True
    info._process = _DeadProcess()
    monkeypatch.setattr(manager_module.random, "uniform", lambda *_args: 0.0)
    monkeypatch.setattr(
        manager_module.time,
        "sleep",
        lambda _seconds: manager._stop_monitor.set(),
    )

    manager._monitor_loop()

    assert info.is_running is False
    assert info.is_reconnecting is True
    assert info._process is None
