from __future__ import annotations

import threading
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

import yolov8.core.multi_camera_stream as stream_module
from yolov8.core.multi_camera_config import MultiCameraSettings
from yolov8.core.multi_camera_stream import CameraStream


BASE_MULTI_CAMERA_CONFIG = {
    "conf_threshold": 0.25,
    "iou_threshold": 0.45,
    "frame_skip": 0,
    "sync_mode": True,
    "max_sources": 4,
    "fps_target": 30.0,
    "capture_open_retry_attempts": 3,
    "capture_open_retry_initial_delay_sec": 0.0,
    "capture_open_retry_max_delay_sec": 0.0,
    "capture_reconnect_interval_sec": 0.0,
    "capture_success_sleep_sec": 0.0,
    "thread_stop_timeout_ms": 10,
    "idle_wait_sec": 0.0,
    "preview_wait_ms": 1,
    "output_timestamp_format": "%Y%m%d_%H%M%S_%f",
    "output_image_extension": ".jpg",
}


def settings(**changes: Any) -> MultiCameraSettings:
    configured = MultiCameraSettings.from_config(
        {"multi_camera": BASE_MULTI_CAMERA_CONFIG}
    )
    return replace(configured, **changes)


class FakeCapture:
    def __init__(
        self,
        *,
        opened: bool = True,
        reads: list[tuple[bool, Any]] | None = None,
    ) -> None:
        self.opened = opened
        self.reads = list(reads or [])
        self.released = 0

    def isOpened(self) -> bool:
        return self.opened

    def read(self) -> tuple[bool, Any]:
        return self.reads.pop(0)

    def release(self) -> None:
        self.released += 1
        self.opened = False


class FakeEngine:
    model = object()

    def __init__(self, results: Any = None) -> None:
        self.results = results
        self.calls: list[tuple[Any, dict[str, Any]]] = []

    def predict_raw(self, source: Any, **kwargs: Any) -> Any:
        self.calls.append((source, kwargs))
        if isinstance(self.results, Exception):
            raise self.results
        return self.results


def make_stream(**kwargs: Any) -> CameraStream:
    defaults = {
        "source": "0",
        "camera_id": 0,
        "model": FakeEngine([]),
        "settings": settings(),
    }
    defaults.update(kwargs)
    return CameraStream(**defaults)


def test_default_config_files_keep_multi_camera_contract_synchronized() -> None:
    root = Path(__file__).resolve().parents[2]
    with (root / "config.yaml").open(encoding="utf-8") as handle:
        root_config = yaml.safe_load(handle)
    with (root / "yolov8/config/default_config.yaml").open(encoding="utf-8") as handle:
        package_config = yaml.safe_load(handle)

    assert root_config["multi_camera"] == package_config["multi_camera"]
    loaded = MultiCameraSettings.from_config(root_config)
    assert loaded.max_sources == 4
    assert loaded.output_image_extension == ".jpg"


def test_settings_support_dotted_getters_with_keyword_only_default() -> None:
    values = {
        f"multi_camera.{key}": value for key, value in BASE_MULTI_CAMERA_CONFIG.items()
    }

    class Config:
        def get(self, key: str, *, default: Any) -> Any:
            return values.get(key, default)

    loaded = MultiCameraSettings.from_config(Config())

    assert loaded.capture_join_timeout_seconds == pytest.approx(0.01)
    assert loaded.sync_mode is True


def test_settings_support_flat_dotted_mappings_and_reject_null_values() -> None:
    flat = {
        f"multi_camera.{key}": value for key, value in BASE_MULTI_CAMERA_CONFIG.items()
    }
    assert MultiCameraSettings.from_config(flat).fps_target == pytest.approx(30.0)

    flat["multi_camera.fps_target"] = None
    with pytest.raises(KeyError, match="fps_target"):
        MultiCameraSettings.from_config(flat)


def test_settings_reject_missing_and_non_config_sources() -> None:
    incomplete = {"multi_camera": dict(BASE_MULTI_CAMERA_CONFIG)}
    incomplete["multi_camera"].pop("fps_target")

    with pytest.raises(KeyError, match="fps_target"):
        MultiCameraSettings.from_config(incomplete)
    with pytest.raises(TypeError, match=r"provide get\(\)"):
        MultiCameraSettings.from_config(object())


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("conf_threshold", True),
        ("conf_threshold", float("inf")),
        ("iou_threshold", 1.1),
        ("frame_skip", -1),
        ("frame_skip", 1.5),
        ("frame_skip", True),
        ("frame_skip", object()),
        ("sync_mode", "yes"),
        ("max_sources", 0),
        ("max_sources", True),
        ("max_sources", object()),
        ("fps_target", 0),
        ("fps_target", object()),
        ("capture_open_retry_attempts", 0),
        ("capture_open_retry_initial_delay_sec", -1),
        ("capture_open_retry_max_delay_sec", -1),
        ("capture_reconnect_interval_sec", -1),
        ("capture_success_sleep_sec", -1),
        ("thread_stop_timeout_ms", 0),
        ("idle_wait_sec", -1),
        ("preview_wait_ms", 0),
        ("output_timestamp_format", ""),
        ("output_timestamp_format", "../unsafe"),
        ("output_image_extension", "jpg"),
        ("output_image_extension", object()),
    ],
)
def test_settings_reject_invalid_values(field: str, value: Any) -> None:
    config = dict(BASE_MULTI_CAMERA_CONFIG)
    config[field] = value

    with pytest.raises(ValueError):
        MultiCameraSettings.from_config({"multi_camera": config})


def test_settings_reject_retry_maximum_below_initial_delay() -> None:
    config = dict(BASE_MULTI_CAMERA_CONFIG)
    config["capture_open_retry_initial_delay_sec"] = 2
    config["capture_open_retry_max_delay_sec"] = 1

    with pytest.raises(ValueError, match="greater than or equal"):
        MultiCameraSettings.from_config({"multi_camera": config})


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"source": ""}, ValueError),
        ({"source": "bad\nsource"}, ValueError),
        ({"camera_id": -1}, ValueError),
        ({"camera_id": True}, ValueError),
        ({"model": None}, TypeError),
        ({"conf_threshold": "0.5"}, TypeError),
        ({"conf_threshold": float("nan")}, ValueError),
        ({"iou_threshold": 2.0}, ValueError),
    ],
)
def test_camera_stream_validates_constructor_inputs(
    overrides: dict[str, Any],
    error: type[Exception],
) -> None:
    with pytest.raises(error):
        make_stream(**overrides)


def test_capture_helpers_detach_replace_and_release_safely() -> None:
    stream = make_stream()
    first = FakeCapture()
    second = FakeCapture()

    assert stream._release_capture(None)
    assert not stream._release_capture(object())
    stream._replace_capture(first)
    assert stream._capture_snapshot() is first
    assert stream._detach_capture(second) is None
    stream._replace_capture(second)

    assert first.released == 1
    assert stream._detach_capture(second) is second
    assert stream.cap is None


def test_replace_capture_isolates_release_failure() -> None:
    class BrokenCapture:
        def release(self) -> None:
            raise RuntimeError("release failed")

    stream = make_stream()
    replacement = FakeCapture()
    stream.cap = BrokenCapture()

    stream._replace_capture(replacement)

    assert stream.cap is replacement


def test_open_camera_retries_releases_rejected_captures_and_normalizes_index() -> None:
    captures = [FakeCapture(opened=False), FakeCapture(opened=False), FakeCapture()]
    sources: list[Any] = []

    def factory(source: Any) -> FakeCapture:
        sources.append(source)
        return captures[len(sources) - 1]

    stream = make_stream(capture_factory=factory)

    assert stream._open_camera()
    assert sources == [0, 0, 0]
    assert captures[0].released == 1
    assert captures[1].released == 1
    assert stream.cap is captures[2]
    assert stream.retry_count == 0


def test_open_camera_reports_terminal_failure_and_supports_cancellation() -> None:
    failed = make_stream(capture_factory=lambda _source: FakeCapture(opened=False))

    with pytest.raises(ConnectionError):
        failed._open_camera()
    assert failed.retry_count == failed.settings.open_retry_attempts
    assert failed.last_error_time > 0

    cancelled = make_stream(
        settings=settings(
            open_retry_initial_delay_seconds=1.0,
            open_retry_max_delay_seconds=1.0,
        ),
        capture_factory=lambda _source: FakeCapture(opened=False),
    )
    cancelled._stop_event.set()
    with pytest.raises(RuntimeError, match="cancelled"):
        cancelled._open_camera()


def test_open_camera_validates_capture_protocol_and_isolates_rejected_release() -> None:
    class InvalidCapture:
        def release(self) -> None:
            raise RuntimeError("release failed")

    stream = make_stream(
        settings=settings(open_retry_attempts=1),
        capture_factory=lambda _source: InvalidCapture(),
    )

    with pytest.raises(TypeError, match=r"provide isOpened\(\)"):
        stream._open_camera()

    factory_failure = make_stream(
        settings=settings(open_retry_attempts=1),
        capture_factory=lambda _source: (_ for _ in ()).throw(
            RuntimeError("factory failed")
        ),
    )
    with pytest.raises(RuntimeError, match="factory failed"):
        factory_failure._open_camera()


def test_rtsp_start_and_stop_are_idempotent() -> None:
    class Manager:
        def __init__(self) -> None:
            self.added: list[dict[str, Any]] = []
            self.started: list[str] = []
            self.removed: list[str] = []

        def add_stream(self, **kwargs: Any) -> None:
            self.added.append(kwargs)

        def start_stream(self, channel_id: str) -> bool:
            self.started.append(channel_id)
            return True

        def remove_stream(self, channel_id: str) -> bool:
            self.removed.append(channel_id)
            return True

    manager = Manager()
    stream = make_stream(source="rtsp://camera", rtsp_manager=manager)

    assert stream.start()
    assert stream.start()
    assert stream.stop()
    assert stream.stop()
    assert len(manager.added) == 1
    assert manager.started == ["0"]
    assert manager.removed == ["0"]


def test_rtsp_start_failure_rolls_back_and_failed_remove_can_be_retried() -> None:
    class Manager:
        remove_results = iter([False, True])

        def add_stream(self, **_kwargs: Any) -> None:
            return None

        def start_stream(self, _channel_id: str) -> bool:
            return False

        def remove_stream(self, _channel_id: str) -> bool:
            return next(self.remove_results)

    stream = make_stream(source="rtsp://camera", rtsp_manager=Manager())

    with pytest.raises(RuntimeError, match="failed to start"):
        stream.start()
    assert stream._rtsp_registered
    assert stream.stop()
    assert not stream._rtsp_registered


def test_rtsp_rollback_and_stop_isolate_manager_exceptions() -> None:
    class Manager:
        def add_stream(self, **_kwargs: Any) -> None:
            return None

        def start_stream(self, _channel_id: str) -> bool:
            return False

        def remove_stream(self, _channel_id: str) -> bool:
            raise RuntimeError("remove failed")

    stream = make_stream(source="rtsp://camera", rtsp_manager=Manager())
    with pytest.raises(RuntimeError, match="failed to start"):
        stream.start()
    assert stream._rtsp_registered
    assert not stream.stop()


def test_rtsp_add_failure_and_unsuccessful_stop_are_reported() -> None:
    class AddFailure:
        def add_stream(self, **_kwargs: Any) -> None:
            raise RuntimeError("add failed")

    failed = make_stream(source="rtsp://camera", rtsp_manager=AddFailure())
    with pytest.raises(RuntimeError, match="add failed"):
        failed.start()
    assert not failed._rtsp_registered

    class RemoveFailure:
        def add_stream(self, **_kwargs: Any) -> None:
            return None

        def start_stream(self, _channel_id: str) -> bool:
            return True

        def remove_stream(self, _channel_id: str) -> bool:
            return False

    registered = make_stream(source="rtsp://camera", rtsp_manager=RemoveFailure())
    assert registered.start()
    assert not registered.stop()
    assert registered._rtsp_registered


@pytest.mark.parametrize("cancel_after_start", [False, True])
def test_rtsp_startup_cancellation_rolls_back_registration(
    cancel_after_start: bool,
) -> None:
    class Manager:
        def __init__(self) -> None:
            self.stream: CameraStream | None = None
            self.start_calls = 0
            self.remove_calls = 0

        def add_stream(self, **_kwargs: Any) -> None:
            if not cancel_after_start:
                assert self.stream is not None
                self.stream._stop_event.set()

        def start_stream(self, _channel_id: str) -> bool:
            self.start_calls += 1
            if cancel_after_start:
                assert self.stream is not None
                self.stream._stop_event.set()
            return True

        def remove_stream(self, _channel_id: str) -> bool:
            self.remove_calls += 1
            return True

    manager = Manager()
    stream = make_stream(source="rtsp://camera", rtsp_manager=manager)
    manager.stream = stream

    with pytest.raises(RuntimeError, match="cancelled"):
        stream.start()

    assert manager.start_calls == int(cancel_after_start)
    assert manager.remove_calls == 1
    assert not stream._rtsp_registered
    assert not stream._starting


def test_local_start_and_stop_manage_capture_and_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capture = FakeCapture()
    threads: list[Any] = []

    class Thread:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.started = False
            self.joined: list[float] = []
            threads.append(self)

        def start(self) -> None:
            self.started = True

        def is_alive(self) -> bool:
            return False

        def join(self, timeout: float) -> None:
            self.joined.append(timeout)

    monkeypatch.setattr(stream_module.threading, "Thread", Thread)
    stream = make_stream(capture_factory=lambda _source: capture)

    assert stream.start()
    assert threads[0].started
    assert stream.stop()
    assert capture.released == 1
    assert threads[0].joined == [stream.settings.capture_join_timeout_seconds]
    assert stream._capture_thread is None


def test_start_rejects_previous_live_thread_and_allows_background_reconnect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class LiveThread:
        def is_alive(self) -> bool:
            return True

    stream = make_stream()
    stream._capture_thread = LiveThread()
    with pytest.raises(RuntimeError, match="still running"):
        stream.start()

    class IdleThread:
        def __init__(self, **_kwargs: Any) -> None:
            self.started = False

        def start(self) -> None:
            self.started = True

        def is_alive(self) -> bool:
            return False

        def join(self, timeout: float) -> None:
            assert timeout > 0

    monkeypatch.setattr(stream_module.threading, "Thread", IdleThread)
    reconnecting = make_stream(
        settings=settings(open_retry_attempts=1),
        capture_factory=lambda _source: FakeCapture(opened=False),
    )
    assert reconnecting.start()
    assert reconnecting.cap is None
    assert reconnecting.stop()


def test_stop_cancels_an_in_progress_local_open_without_leaking_capture() -> None:
    entered_factory = threading.Event()
    continue_factory = threading.Event()
    capture = FakeCapture()
    failures: list[Exception] = []

    def factory(_source: Any) -> FakeCapture:
        entered_factory.set()
        assert continue_factory.wait(timeout=2.0)
        return capture

    stream = make_stream(
        settings=settings(open_retry_attempts=1),
        capture_factory=factory,
    )

    def start_stream() -> None:
        try:
            stream.start()
        except Exception as exc:
            failures.append(exc)

    worker = threading.Thread(target=start_stream)
    worker.start()
    assert entered_factory.wait(timeout=2.0)
    with pytest.raises(RuntimeError, match="already in progress"):
        stream.start()
    assert stream.stop()
    continue_factory.set()
    worker.join(timeout=2.0)

    assert not worker.is_alive()
    assert len(failures) == 1
    assert "cancelled" in str(failures[0])
    assert stream.cap is None
    assert capture.released == 1
    assert stream._capture_thread is None


def test_cancelled_local_start_isolates_capture_release_failure() -> None:
    class BrokenCapture:
        def release(self) -> None:
            raise RuntimeError("release failed")

    stream = make_stream()

    def open_camera() -> bool:
        stream.cap = BrokenCapture()
        stream._stop_event.set()
        return True

    stream._open_camera = open_camera

    with pytest.raises(RuntimeError, match="cancelled"):
        stream.start()

    assert stream.cap is None
    assert not stream.is_running
    assert not stream._starting


def test_local_thread_start_failure_releases_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capture = FakeCapture()

    class BrokenThread:
        def __init__(self, **_kwargs: Any) -> None:
            return None

        def start(self) -> None:
            raise RuntimeError("thread failed")

        def is_alive(self) -> bool:
            return False

    monkeypatch.setattr(stream_module.threading, "Thread", BrokenThread)
    stream = make_stream(capture_factory=lambda _source: capture)

    with pytest.raises(RuntimeError, match="thread failed"):
        stream.start()
    assert not stream.is_running
    assert stream.cap is None
    assert capture.released == 1


def test_thread_start_failure_after_open_failure_has_no_capture_to_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class BrokenThread:
        def __init__(self, **_kwargs: Any) -> None:
            return None

        def start(self) -> None:
            raise RuntimeError("thread failed")

    monkeypatch.setattr(stream_module.threading, "Thread", BrokenThread)
    stream = make_stream(
        settings=settings(open_retry_attempts=1),
        capture_factory=lambda _source: FakeCapture(opened=False),
    )

    with pytest.raises(RuntimeError, match="thread failed"):
        stream.start()
    assert stream.cap is None


def test_stop_reports_a_live_or_current_capture_thread() -> None:
    class LiveThread:
        def join(self, timeout: float) -> None:
            assert timeout > 0

        def is_alive(self) -> bool:
            return True

    stream = make_stream()
    stream.is_running = True
    stream._capture_thread = LiveThread()
    assert not stream.stop()
    assert stream._capture_thread is not None

    stream._capture_thread = threading.current_thread()
    assert not stream.stop()


def test_stop_isolates_capture_release_and_thread_join_failures() -> None:
    class BrokenCapture:
        def release(self) -> None:
            raise RuntimeError("release failed")

    class BrokenJoinThread:
        def join(self, timeout: float) -> None:
            raise RuntimeError(f"join failed after {timeout}")

        def is_alive(self) -> bool:
            return False

    stream = make_stream()
    stream.cap = BrokenCapture()
    stream._capture_thread = BrokenJoinThread()

    assert not stream.stop()
    assert stream._capture_thread is None


def test_capture_loop_publishes_one_valid_frame_and_releases_failed_capture() -> None:
    frame = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    stream = make_stream()

    class OneFrameCapture(FakeCapture):
        def read(self) -> tuple[bool, Any]:
            stream._stop_event.set()
            return True, frame

    capture = OneFrameCapture()
    stream.cap = capture
    stream.is_running = True
    stream._capture_loop()

    success, returned = stream.read_frame()
    assert success
    np.testing.assert_array_equal(returned, frame)
    assert returned is not frame
    assert stream.read_frame() == (False, None)

    stream._stop_event.clear()
    stream.is_running = True

    class FailedCapture(FakeCapture):
        def read(self) -> tuple[bool, Any]:
            stream._stop_event.set()
            return False, None

    failed = FailedCapture()
    stream.cap = failed
    stream._capture_loop()
    assert failed.released == 1
    assert stream.cap is None
    assert stream.last_error_time > 0


def test_capture_loop_handles_reconnect_status_read_and_release_failures() -> None:
    reconnecting = make_stream()
    reconnecting.is_running = True

    def failed_open() -> bool:
        reconnecting._stop_event.set()
        raise ConnectionError("offline")

    reconnecting._open_camera = failed_open
    reconnecting._capture_loop()

    class BrokenStatus:
        def isOpened(self) -> bool:
            status_stream._stop_event.set()
            raise RuntimeError("status failed")

    status_stream = make_stream()
    status_stream.cap = BrokenStatus()
    status_stream.is_running = True
    status_stream._open_camera = lambda: True
    status_stream._capture_loop()

    class BrokenRead(FakeCapture):
        def read(self) -> tuple[bool, Any]:
            read_stream._stop_event.set()
            raise RuntimeError("read failed")

    read_stream = make_stream()
    read_capture = BrokenRead()
    read_stream.cap = read_capture
    read_stream.is_running = True
    read_stream._capture_loop()
    assert read_capture.released == 1

    class BrokenRelease(FakeCapture):
        def read(self) -> tuple[bool, Any]:
            release_stream._stop_event.set()
            return False, None

        def release(self) -> None:
            raise RuntimeError("release failed")

    release_stream = make_stream()
    release_stream.cap = BrokenRelease()
    release_stream.is_running = True
    release_stream._capture_loop()
    assert release_stream.cap is None

    class DetachedDuringRead(FakeCapture):
        def read(self) -> tuple[bool, Any]:
            detached_stream._detach_capture(self)
            detached_stream._stop_event.set()
            return False, None

    detached_stream = make_stream()
    detached_stream.cap = DetachedDuringRead()
    detached_stream.is_running = True
    detached_stream._capture_loop()
    assert detached_stream.cap is None


def test_capture_loop_respects_reconnect_cooldown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = make_stream(settings=settings(reconnect_interval_seconds=5.0))
    stream.is_running = True
    open_calls: list[bool] = []
    wait_calls = 0

    def open_camera() -> bool:
        open_calls.append(True)
        return True

    def wait(_timeout: float) -> bool:
        nonlocal wait_calls
        wait_calls += 1
        if wait_calls == 2:
            stream._stop_event.set()
        return stream._stop_event.is_set()

    stream._open_camera = open_camera
    monkeypatch.setattr(stream._stop_event, "wait", wait)
    monkeypatch.setattr(stream_module.time, "monotonic", lambda: 1.0)

    stream._capture_loop()

    assert len(open_calls) == 1
    assert wait_calls == 2


@pytest.mark.parametrize(
    "packet",
    [
        ("too", "short"),
        (np.zeros((2, 2, 3), dtype=np.uint8), "session", -1, 1.0),
        (np.zeros((2, 2, 3), dtype=np.uint8), "session", 1, float("nan")),
        (np.array([], dtype=np.uint8), "session", 1, 1.0),
    ],
)
def test_rtsp_packet_reader_rejects_invalid_packets(packet: Any) -> None:
    class Manager:
        def get_frame_packet(self, _channel_id: str) -> Any:
            return packet

    stream = make_stream(rtsp_manager=Manager())
    stream.is_running = True

    assert stream.read_frame() == (False, None)


def test_rtsp_packet_and_legacy_readers_copy_frames_and_track_freshness() -> None:
    frame = np.ones((3, 4, 3), dtype=np.uint8)

    class PacketManager:
        packets = iter(
            [
                (frame, "session", 7, 2.5),
                (frame, "session", 7, 2.5),
                None,
            ]
        )

        def get_frame_packet(self, _channel_id: str) -> Any:
            return next(self.packets)

    packet_stream = make_stream(rtsp_manager=PacketManager())
    packet_stream.is_running = True
    success, copied = packet_stream.read_frame()
    assert success and copied is not frame
    assert packet_stream.frame_count == 7
    assert packet_stream.last_timestamp == 2.5
    assert packet_stream.read_frame() == (False, None)
    assert packet_stream.read_frame() == (False, None)

    class LegacyManager:
        def get_frame(self, _channel_id: str) -> np.ndarray:
            return frame

    legacy_stream = make_stream(rtsp_manager=LegacyManager())
    legacy_stream.is_running = True
    success, copied = legacy_stream.read_frame()
    assert success and copied is not frame
    assert legacy_stream.frame_count == 1

    missing_reader = make_stream(rtsp_manager=object())
    missing_reader.is_running = True
    with pytest.raises(TypeError, match="frame reader"):
        missing_reader.read_frame()


def test_stream_context_not_running_and_invalid_legacy_frame_paths() -> None:
    stream = make_stream()
    assert stream.read_frame() == (False, None)
    assert not stream._valid_frame(np.ones((2, 2), dtype=np.complex64))

    class Manager:
        def add_stream(self, **_kwargs: Any) -> None:
            return None

        def start_stream(self, _channel_id: str) -> bool:
            return True

        def remove_stream(self, _channel_id: str) -> bool:
            return True

        def get_frame(self, _channel_id: str) -> None:
            return None

    managed = make_stream(rtsp_manager=Manager())
    with managed as entered:
        assert entered is managed
        assert managed.read_frame() == (False, None)
    assert not managed.is_running


def test_detect_frame_supports_engine_model_validation_and_failure() -> None:
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    result = object()
    engine = FakeEngine([result])
    stream = make_stream(model=engine)

    assert stream.detect_frame(frame) is result
    assert engine.calls[0][1]["conf"] == stream.conf_threshold

    class Model:
        def predict(self, source: Any, **_kwargs: Any) -> list[Any]:
            assert source is frame
            return [result]

    model_stream = make_stream(model=Model())
    assert model_stream.detect_frame(frame) is result

    failed = make_stream(model=FakeEngine(RuntimeError("inference failed")))
    assert failed.detect_frame(frame) is None
    assert make_stream(model=object()).detect_frame(frame) is None
    with pytest.raises(ValueError, match="finite numeric image"):
        stream.detect_frame(np.array([], dtype=np.uint8))
