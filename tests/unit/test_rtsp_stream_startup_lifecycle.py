from __future__ import annotations

from multiprocessing import shared_memory

from yolov8.core import rtsp_stream_manager as manager_module
from yolov8.core.rtsp_stream_manager import RTSPStreamManager


class _FakeSharedMemory:
    def __init__(self, size: int) -> None:
        self.buf = bytearray(max(size, 128))

    def close(self) -> None:
        return None

    def unlink(self) -> None:
        return None


class _StartupRaceProcess:
    def __init__(self, *, on_start, **_kwargs) -> None:
        self._on_start = on_start
        self._alive = False
        self.pid = 4242

    def start(self) -> None:
        self._on_start()
        self._alive = True

    def is_alive(self) -> bool:
        return self._alive

    def terminate(self) -> None:
        self._alive = False

    def kill(self) -> None:
        self._alive = False

    def join(self, timeout=None) -> None:
        del timeout

    def close(self) -> None:
        return None


def test_stream_is_not_published_running_before_process_start(monkeypatch) -> None:
    manager = RTSPStreamManager(namespace="startup-race")
    info = manager.add_stream("camera", "0")

    def fake_shared_memory(*, name, create=False, size=0):
        del name
        if not create:
            raise FileNotFoundError
        return _FakeSharedMemory(size)

    def process_factory(**kwargs):
        def simulate_existing_monitor() -> None:
            if info.is_running:
                info._process = None

        return _StartupRaceProcess(on_start=simulate_existing_monitor, **kwargs)

    monkeypatch.setattr(shared_memory, "SharedMemory", fake_shared_memory)
    monkeypatch.setattr(manager, "_worker_process_factory", process_factory)
    monkeypatch.setattr(manager, "_ensure_monitor_running", lambda: None)

    assert manager.start_stream("camera") is True
    assert info.is_running is True
    assert info._process is not None
    assert info._process.pid == 4242

    manager.stop_stream("camera")
    assert info.is_running is False
    assert info._process is None


def test_process_factory_failure_releases_allocated_shared_memory(monkeypatch) -> None:
    manager = RTSPStreamManager(namespace="factory-failure")
    info = manager.add_stream("camera", "0")
    allocated = []

    class _TrackedSharedMemory(_FakeSharedMemory):
        def __init__(self, size: int) -> None:
            super().__init__(size)
            self.closed = False
            self.unlinked = False

        def close(self) -> None:
            self.closed = True

        def unlink(self) -> None:
            self.unlinked = True

    def fake_shared_memory(*, name, create=False, size=0):
        del name
        if not create:
            raise FileNotFoundError
        memory = _TrackedSharedMemory(size)
        allocated.append(memory)
        return memory

    def fail_factory(**_kwargs):
        raise RuntimeError("worker construction failed")

    monkeypatch.setattr(shared_memory, "SharedMemory", fake_shared_memory)
    monkeypatch.setattr(manager, "_worker_process_factory", fail_factory)

    assert manager.start_stream("camera") is False
    assert len(allocated) == 1
    assert allocated[0].closed is True
    assert allocated[0].unlinked is True
    assert info._shm_obj is None
    assert info._process is None
    assert info.is_running is False
    assert "worker construction failed" in info.error_msg


def test_start_and_stop_are_serialized_per_stream(monkeypatch) -> None:
    manager = RTSPStreamManager(namespace="lifecycle-lock")
    info = manager.add_stream("camera", "0")
    info._lifecycle_lock.acquire()
    try:
        assert manager.start_stream("camera") is False
    finally:
        info._lifecycle_lock.release()

    cleanup_calls = []
    monkeypatch.setattr(
        manager,
        "_cleanup_stream_resources",
        lambda stream: cleanup_calls.append(stream.channel_id),
    )
    manager.stop_stream("camera")
    assert cleanup_calls == ["camera"]


def test_reconnect_uses_configured_startup_timeout() -> None:
    class _Config:
        @staticmethod
        def get(key, default=None):
            values = {
                "inference.startup_timeout_sec": 30.0,
                "inference.rtsp_startup_timeout_sec": 25.0,
                "inference.rtsp_reconnect_startup_timeout_sec": 25.0,
            }
            return values.get(key, default)

    manager = RTSPStreamManager(cfg=_Config(), namespace="reconnect-timeout")
    info = manager.add_stream("camera", "0")

    assert manager._stream_startup_timeout(info) == 25.0
    info._consecutive_reconnects = 1
    assert manager._stream_startup_timeout(info) == 25.0


def test_stopped_stream_is_not_requeued_by_stale_monitor(monkeypatch) -> None:
    manager = RTSPStreamManager(namespace="stale-monitor")
    info = manager.add_stream("camera", "0")
    cleanup_calls = []
    monkeypatch.setattr(
        manager,
        "_cleanup_stream_resources",
        lambda stream: cleanup_calls.append(stream.channel_id),
    )

    info.is_running = False
    assert manager._quarantine_stream_for_reconnect(info, "stale") is None
    assert cleanup_calls == []
    assert info.is_reconnecting is False


def test_reconnect_waits_until_rtsp_path_is_ready(monkeypatch) -> None:
    manager = RTSPStreamManager(namespace="reconnect-probe")
    info = manager.add_stream("camera", "rtsp://127.0.0.1:8554/live")
    info.is_reconnecting = True
    monkeypatch.setattr(manager_module, "rtsp_describe_status", lambda *_args, **_kwargs: 404)

    assert manager._defer_reconnect_until_source_ready(info) is True
    assert info.is_reconnecting is True
    assert info.retry_in_sec == manager.rtsp_reconnect_probe_retry_sec
    assert "404" in info.error_msg


def test_explicit_stop_wins_over_stale_reconnect_attempt(monkeypatch) -> None:
    manager = RTSPStreamManager(namespace="reconnect-stop")
    info = manager.add_stream("camera", "rtsp://127.0.0.1:8554/live")
    started = []
    monkeypatch.setattr(manager, "_start_stream", lambda stream: started.append(stream) or True)

    info.is_reconnecting = False
    assert manager._start_reconnecting_stream(info) is False
    assert started == []


def test_reconnect_state_remains_visible_until_new_process_is_running(
    monkeypatch,
) -> None:
    manager = RTSPStreamManager(namespace="reconnect-state-transition")
    info = manager.add_stream("camera", "rtsp://127.0.0.1:8554/live")
    observed = []

    def complete_start(stream) -> bool:
        observed.append((stream.is_running, stream.is_reconnecting))
        with stream._lock:
            stream.is_running = True
            stream.is_reconnecting = False
        return True

    monkeypatch.setattr(manager, "_start_stream", complete_start)
    info.is_reconnecting = True

    assert manager._start_reconnecting_stream(info) is True
    assert observed == [(False, True)]
    assert info.is_running is True
    assert info.is_reconnecting is False


def test_real_reconnect_start_has_no_false_false_status_gap(monkeypatch) -> None:
    manager = RTSPStreamManager(namespace="reconnect-process-transition")
    info = manager.add_stream("camera", "0")
    observed = []

    def fake_shared_memory(*, name, create=False, size=0):
        del name
        if not create:
            raise FileNotFoundError
        return _FakeSharedMemory(size)

    def process_factory(**kwargs):
        return _StartupRaceProcess(
            on_start=lambda: observed.append(
                (info.is_running, info.is_reconnecting)
            ),
            **kwargs,
        )

    monkeypatch.setattr(shared_memory, "SharedMemory", fake_shared_memory)
    monkeypatch.setattr(manager, "_worker_process_factory", process_factory)
    monkeypatch.setattr(manager, "_ensure_monitor_running", lambda: None)
    info.is_reconnecting = True

    assert manager._start_reconnecting_stream(info) is True
    assert observed == [(False, True)]
    assert info.is_running is True
    assert info.is_reconnecting is False
    manager.stop_stream("camera")


def test_failed_reconnect_start_is_rescheduled(monkeypatch) -> None:
    manager = RTSPStreamManager(namespace="reconnect-retry")
    manager.backoff_base_sec = 0.1
    manager.backoff_max_sec = 0.1
    manager.reconnect_jitter_ratio = 0.0
    info = manager.add_stream("camera", "rtsp://127.0.0.1:8554/live")
    info.is_reconnecting = True
    info._consecutive_reconnects = 1
    monkeypatch.setattr(manager, "_start_stream", lambda _stream: False)

    assert manager._start_reconnecting_stream(info) is False
    assert info.is_reconnecting is True
    assert info.retry_in_sec == 0.1
    assert info._reconnect_time > 0.0
