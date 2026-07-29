from __future__ import annotations

import asyncio
import socket
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from yolov8.utils.api import web_mirror
from yolov8.utils.api import web_mirror_transport


def _config(**overrides):
    values = {
        "host": "127.0.0.1",
        "port": 0,
        "jpeg_quality": 80,
        "max_fps": 1000.0,
        "max_clients": 4,
        "max_frame_bytes": 1048576,
        "control_message_max_bytes": 1024,
        "startup_timeout_sec": 2.0,
        "shutdown_timeout_sec": 2.0,
        "broadcast_timeout_sec": 0.5,
        "websocket_heartbeat_sec": 5.0,
        "reconnect_delay_ms": 250,
        "health_poll_interval_ms": 500,
        "allowed_control_actions": ["pause", "resume", "snapshot"],
        "auth_token_env": "TEST_WEB_MIRROR_TOKEN",
        "require_token_for_remote": True,
        "access_log": False,
    }
    values.update(overrides)
    return {"web_mirror": values}


@pytest.fixture(autouse=True)
def _clean_singleton():
    web_mirror.stop_web_mirror()
    yield
    web_mirror.stop_web_mirror()


def test_frame_encoding_rejection_and_rate_limit(monkeypatch) -> None:
    server = web_mirror.WebMirrorServer(cfg=_config(max_fps=10.0, max_frame_bytes=3))
    clock = iter([1.0, 1.01, 1.2, 1.4])
    monkeypatch.setattr(web_mirror.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(
        web_mirror.cv2,
        "imencode",
        lambda *_args, **_kwargs: (True, np.frombuffer(b"abc", dtype=np.uint8)),
    )

    assert server.push_frame(object()) is True
    assert server.push_frame(object()) is False

    monkeypatch.setattr(
        web_mirror.cv2,
        "imencode",
        lambda *_args, **_kwargs: (True, np.frombuffer(b"abcd", dtype=np.uint8)),
    )
    assert server.push_frame(object()) is False
    monkeypatch.setattr(web_mirror.cv2, "imencode", lambda *_args, **_kwargs: (False, None))
    assert server.push_frame(object()) is False

    status = server.get_status()
    assert status["frames_accepted"] == 1
    assert status["frames_dropped_rate"] == 1
    assert status["frames_rejected"] == 2


def test_frame_encoder_exception_does_not_consume_rate_slot(monkeypatch) -> None:
    server = web_mirror.WebMirrorServer(cfg=_config(max_fps=1.0))
    calls = {"count": 0}

    def _encode(*_args, **_kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("bad frame")
        return True, np.frombuffer(b"jpeg", dtype=np.uint8)

    monkeypatch.setattr(web_mirror.cv2, "imencode", _encode)
    monkeypatch.setattr(web_mirror.time, "monotonic", lambda: 10.0)

    assert server.push_frame(object()) is False
    assert server.push_frame(object()) is True
    assert server.get_status()["frames_rejected"] == 1


def test_control_handler_success_failure_and_validation() -> None:
    received = []
    assert web_mirror.WebMirrorServer(cfg=_config())._on_control_signal({"action": "pause"}) is True
    server = web_mirror.WebMirrorServer(
        cfg=_config(),
        control_handler=lambda payload: received.append(payload),
    )

    assert server._on_control_signal({"action": "pause"}) is True
    assert received == [{"action": "pause"}]
    server.set_control_handler(lambda _payload: (_ for _ in ()).throw(RuntimeError("failed")))
    assert server._on_control_signal({"action": "resume"}) is False
    with pytest.raises(TypeError):
        server.set_control_handler(object())


def test_start_stop_context_and_restart_contract() -> None:
    server = web_mirror.WebMirrorServer(cfg=_config())

    with server as running:
        assert running is server
        assert server.running is True
        assert server.port > 0
        server.start()
        assert server.is_alive()

    assert server.running is False
    assert server.is_alive() is False
    assert server.stop() is True
    with pytest.raises(RuntimeError, match="cannot be started"):
        server.start()


def test_stop_before_start_rejects_future_frames() -> None:
    server = web_mirror.WebMirrorServer(cfg=_config())

    assert server.stop() is True
    assert server.push_frame(np.zeros((2, 2, 3), dtype=np.uint8)) is False
    assert server.get_status()["frames_rejected"] == 1
    with pytest.raises(RuntimeError, match="cannot be started"):
        server.start()


def test_startup_port_collision_is_reported_and_thread_exits() -> None:
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    occupied_port = listener.getsockname()[1]
    server = web_mirror.WebMirrorServer(cfg=_config(port=occupied_port))

    try:
        with pytest.raises(RuntimeError, match="startup failed"):
            server.start_and_wait()
    finally:
        listener.close()
        server.stop()

    assert server.is_alive() is False
    assert server.get_status()["last_error"]


def test_singleton_is_thread_safe_and_rejects_conflicting_settings() -> None:
    cfg = _config()
    instances = []

    def _load() -> None:
        instances.append(web_mirror.get_web_mirror(cfg=cfg))

    callers = [threading.Thread(target=_load) for _ in range(6)]
    for caller in callers:
        caller.start()
    for caller in callers:
        caller.join(3)

    assert len(instances) == 6
    assert len({id(instance) for instance in instances}) == 1
    server = instances[0]
    with pytest.raises(RuntimeError, match="different host"):
        web_mirror.get_web_mirror(host="localhost")
    with pytest.raises(RuntimeError, match="different port"):
        web_mirror.get_web_mirror(port=12345)
    with pytest.raises(RuntimeError, match="different config"):
        web_mirror.get_web_mirror(cfg=_config())
    assert web_mirror.stop_web_mirror() is True
    assert not server.is_alive()


def test_status_uptime_and_no_owned_thread_leak() -> None:
    server = web_mirror.WebMirrorServer(cfg=_config()).start_and_wait()
    assert server.get_status()["uptime_seconds"] is not None
    assert server.stop()

    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        owned = [thread.name for thread in threading.enumerate() if thread.name.startswith("WebMirror")]
        if not owned:
            break
        time.sleep(0.01)
    assert owned == []


def test_control_message_validation_and_handler_failure() -> None:
    class FakeSocket:
        def __init__(self) -> None:
            self.sent = []
            self.closed = []

        async def send_json(self, payload) -> None:
            self.sent.append(payload)

        async def close(self, **kwargs) -> None:
            self.closed.append(kwargs)

    async def _exercise() -> None:
        server = web_mirror.WebMirrorServer(
            cfg=_config(control_message_max_bytes=32),
            control_handler=lambda _payload: (_ for _ in ()).throw(RuntimeError("failed")),
        )
        websocket = FakeSocket()

        await server._transport.handle_control_message(websocket, "x" * 33)
        assert websocket.closed[-1]["code"] == 1009
        await server._transport.handle_control_message(websocket, "{bad")
        assert websocket.sent[-1]["error"] == "invalid JSON"
        await server._transport.handle_control_message(websocket, "[]")
        assert websocket.sent[-1]["error"] == "control payload must be an object"
        await server._transport.handle_control_message(websocket, '{"action":"unknown"}')
        assert websocket.sent[-1]["error"] == "unsupported control action"
        await server._transport.handle_control_message(websocket, '{"action":"pause"}')
        assert websocket.sent[-1]["error"] == "control handler failed"
        assert server.get_status()["control_errors"] == 5

    asyncio.run(_exercise())


def test_websocket_error_binary_and_latest_frame_paths(monkeypatch) -> None:
    class FakeRequest:
        query = {}
        headers = {}
        host = "127.0.0.1:5000"
        remote = "test-client"

    class FakeSocket:
        instances = []
        next_messages = []

        def __init__(self, **_kwargs) -> None:
            self.closed = False
            self.sent = []
            self.binary = []
            self.messages = list(self.next_messages)
            self.instances.append(self)

        async def prepare(self, _request) -> None:
            return None

        async def send_json(self, payload, **_kwargs) -> None:
            self.sent.append(payload)

        async def send_bytes(self, payload) -> None:
            self.binary.append(payload)

        def exception(self):
            return None

        def __aiter__(self):
            return self

        async def __anext__(self):
            if not self.messages:
                raise StopAsyncIteration
            return self.messages.pop(0)

    async def _exercise() -> None:
        server = web_mirror.WebMirrorServer(cfg=_config())
        server._transport.latest_jpeg = b"latest"
        monkeypatch.setattr(web_mirror_transport.web, "WebSocketResponse", FakeSocket)

        FakeSocket.next_messages = [SimpleNamespace(type=web_mirror_transport.WSMsgType.ERROR)]
        await server._transport.handle_websocket(FakeRequest())
        error_socket = FakeSocket.instances[-1]
        assert error_socket.binary == [b"latest"]
        assert server.get_status()["last_error"] == "websocket client error"

        FakeSocket.next_messages = [SimpleNamespace(type=web_mirror_transport.WSMsgType.BINARY)]
        await server._transport.handle_websocket(FakeRequest())
        binary_socket = FakeSocket.instances[-1]
        assert binary_socket.sent[-1]["error"] == "binary control is unsupported"
        assert server.get_status()["control_errors"] == 1

    asyncio.run(_exercise())


def test_mjpeg_latest_frame_and_disconnect_cleanup(monkeypatch) -> None:
    class FakeRequest:
        query = {}
        headers = {}
        host = "127.0.0.1:5000"

    class FakeResponse:
        def __init__(self, **_kwargs) -> None:
            self.prepared = False
            self.eof = False

        async def prepare(self, _request) -> None:
            self.prepared = True

        async def write(self, _chunk) -> None:
            raise ConnectionResetError

        async def write_eof(self) -> None:
            self.eof = True

    async def _exercise() -> None:
        server = web_mirror.WebMirrorServer(cfg=_config())
        server._transport.latest_jpeg = b"\xff\xd8jpeg\xff\xd9"
        server._running_event.set()
        monkeypatch.setattr(web_mirror_transport.web, "StreamResponse", FakeResponse)
        response = await server._transport.handle_video_feed(FakeRequest())
        server._running_event.clear()

        assert response.prepared is True
        assert response.eof is True
        assert server.get_status()["clients"] == 0

    asyncio.run(_exercise())


def test_mjpeg_cancellation_is_propagated_and_eof_failure_is_suppressed(monkeypatch) -> None:
    class FakeRequest:
        query = {}
        headers = {}
        host = "127.0.0.1:5000"

    class CancelledResponse:
        def __init__(self, **_kwargs) -> None:
            pass

        async def prepare(self, _request) -> None:
            return None

        async def write(self, _chunk) -> None:
            raise asyncio.CancelledError

        async def write_eof(self) -> None:
            raise RuntimeError("already closed")

    async def _exercise() -> None:
        server = web_mirror.WebMirrorServer(cfg=_config())
        server._transport.latest_jpeg = b"\xff\xd8jpeg\xff\xd9"
        server._running_event.set()
        monkeypatch.setattr(web_mirror_transport.web, "StreamResponse", CancelledResponse)
        with pytest.raises(asyncio.CancelledError):
            await server._transport.handle_video_feed(FakeRequest())
        server._running_event.clear()
        assert server.get_status()["clients"] == 0

    asyncio.run(_exercise())


def test_frame_queue_replacement_broadcast_failures_and_slow_clients() -> None:
    class FakeClient:
        def __init__(self, behavior: str) -> None:
            self.behavior = behavior
            self.closed = behavior == "closed"
            self.close_calls = 0

        async def send_bytes(self, _payload) -> None:
            if self.behavior == "failed":
                raise RuntimeError("send failed")
            if self.behavior == "slow":
                await asyncio.sleep(1)

        async def close(self, **_kwargs) -> None:
            self.close_calls += 1
            self.closed = True

    async def _exercise() -> None:
        server = web_mirror.WebMirrorServer(cfg=_config(broadcast_timeout_sec=0.01))
        transport = server._transport
        transport.start_runtime()

        transport.enqueue_frame(b"first")
        transport.enqueue_frame(b"second")
        assert server.get_status()["frames_dropped_queue"] == 1

        mjpeg_target: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=1)
        mjpeg_target.put_nowait(b"stale")
        transport._mjpeg_clients.add(mjpeg_target)
        success = FakeClient("success")
        failed = FakeClient("failed")
        slow = FakeClient("slow")
        closed = FakeClient("closed")
        transport._websocket_clients.update({success, failed, slow, closed})

        broadcaster = asyncio.create_task(transport.broadcast_frames())
        await asyncio.sleep(0)
        await transport._frame_queue.put(None)
        await broadcaster

        assert await mjpeg_target.get() == b"second"
        assert success in transport._websocket_clients
        assert failed not in transport._websocket_clients
        assert slow not in transport._websocket_clients
        assert closed not in transport._websocket_clients
        assert server.get_status()["frames_delivered"] == 2

        transport._websocket_clients.add(success)
        await transport.close_clients()
        assert success.close_calls == 1
        assert server.get_status()["clients"] == 1
        transport.stop_runtime()

    asyncio.run(_exercise())


def test_frame_enqueue_guards_and_loop_shutdown_race(monkeypatch) -> None:
    server = web_mirror.WebMirrorServer(cfg=_config())
    assert server._transport.enqueue_frame(b"ignored") is False
    assert server._transport.latest_jpeg is None
    asyncio.run(server._transport.broadcast_frames())

    async def _runtime_guard() -> None:
        server._transport.start_runtime()
        with pytest.raises(RuntimeError, match="already started"):
            server._transport.start_runtime()
        assert server._transport.enqueue_frame(b"accepted") is True
        server._transport.signal_broadcaster_stop()
        server._transport.stop_runtime()

    asyncio.run(_runtime_guard())

    class ClosedLoop:
        def call_soon_threadsafe(self, *_args):
            raise RuntimeError("closed")

    server._stop_requested.clear()
    server._loop = ClosedLoop()
    server._running_event.set()
    monkeypatch.setattr(
        web_mirror.cv2,
        "imencode",
        lambda *_args, **_kwargs: (True, np.frombuffer(b"jpeg", dtype=np.uint8)),
    )
    assert server.push_frame(object()) is False
    assert server.get_status()["frames_rejected"] == 1
    server._running_event.clear()


def test_wait_and_stop_timeout_contracts(monkeypatch) -> None:
    server = web_mirror.WebMirrorServer(cfg=_config())
    with pytest.raises(ValueError, match="startup wait"):
        server.wait_until_ready(0)
    with pytest.raises(TimeoutError):
        server.wait_until_ready(0.01)
    server._ready_event.set()
    with pytest.raises(RuntimeError, match="stopped before"):
        server.wait_until_ready(0.01)

    running = web_mirror.WebMirrorServer(cfg=_config()).start_and_wait()
    with pytest.raises(ValueError, match="shutdown wait"):
        running.stop(0)
    assert running.running is True
    assert running.stop()

    current = web_mirror.WebMirrorServer(cfg=_config()).start_and_wait()
    monkeypatch.setattr(web_mirror.threading, "current_thread", lambda: current)
    assert current.stop() is False
    monkeypatch.undo()
    current.join(2)
    assert not current.is_alive()


def test_singleton_startup_failure_clears_global_reference() -> None:
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    cfg = _config(port=listener.getsockname()[1])

    try:
        with pytest.raises(RuntimeError, match="startup failed"):
            web_mirror.get_web_mirror(cfg=cfg)
    finally:
        listener.close()

    assert web_mirror._server is None
    assert web_mirror.stop_web_mirror() is True


def test_direct_serve_handles_preexisting_stop_request() -> None:
    server = web_mirror.WebMirrorServer(cfg=_config())
    server._stop_requested.set()

    asyncio.run(server._serve())

    assert server.running is False
    assert server.port > 0


def test_serve_rejects_missing_listener_socket(monkeypatch) -> None:
    class FakeSite:
        _server = None

        async def start(self) -> None:
            return None

    monkeypatch.setattr(
        web_mirror.web,
        "TCPSite",
        lambda *_args, **_kwargs: FakeSite(),
    )
    server = web_mirror.WebMirrorServer(cfg=_config())

    with pytest.raises(RuntimeError, match="without a listening socket"):
        asyncio.run(server._serve())

    assert server.running is False


def test_runner_setup_failure_still_releases_transport_runtime(monkeypatch) -> None:
    class FailedRunner:
        async def setup(self) -> None:
            raise RuntimeError("runner setup failed")

        async def cleanup(self) -> None:
            raise AssertionError("cleanup must not run before setup completes")

    monkeypatch.setattr(
        web_mirror.web,
        "AppRunner",
        lambda *_args, **_kwargs: FailedRunner(),
    )
    server = web_mirror.WebMirrorServer(cfg=_config())

    with pytest.raises(RuntimeError, match="runner setup failed"):
        asyncio.run(server._serve())

    assert server._transport._frame_queue is None
    assert server._loop is None
    assert server._async_stop is None


def test_unstarted_restart_and_unclean_stop_paths(monkeypatch) -> None:
    restart = web_mirror.WebMirrorServer(cfg=_config())
    restart._start_called = True
    with pytest.raises(RuntimeError, match="cannot be restarted"):
        restart.start()

    unclean = web_mirror.WebMirrorServer(cfg=_config())
    unclean._start_called = True
    monkeypatch.setattr(unclean, "join", lambda _timeout: None)
    monkeypatch.setattr(unclean, "is_alive", lambda: True)
    assert unclean.stop(0.01) is False
