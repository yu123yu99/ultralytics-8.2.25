"""Thread-owned WebSocket and MJPEG mirror server."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
import time
from collections.abc import Callable, Mapping
from typing import Any

import cv2
from aiohttp import web

from yolov8.utils.api.web_mirror_config import WebMirrorSettings
from yolov8.utils.api.web_mirror_transport import WebMirrorTransport


logger = logging.getLogger(__name__)

ControlHandler = Callable[[Mapping[str, Any]], None]


class WebMirrorServer(threading.Thread):
    """Own configuration, frame encoding, and one aiohttp server thread."""

    def __init__(
        self,
        port: int | None = None,
        host: str | None = None,
        cfg: Any = None,
        *,
        control_handler: ControlHandler | None = None,
    ) -> None:
        self._cfg = cfg
        self.settings = WebMirrorSettings.from_config(cfg, host=host, port=port)
        thread_name = f"WebMirrorServer-{self.settings.host}:{self.settings.port}"
        super().__init__(name=thread_name, daemon=True)

        self.host = self.settings.host
        self.port = self.settings.port
        self.configured_port = self.settings.port
        self._control_handler = control_handler
        self._lifecycle_lock = threading.RLock()
        self._stats_lock = threading.Lock()
        self._frame_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._ready_event = threading.Event()
        self._running_event = threading.Event()
        self._stopped_event = threading.Event()
        self._stop_requested = threading.Event()
        self._start_called = False
        self._startup_error: BaseException | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._async_stop: asyncio.Event | None = None
        self._broadcaster_task: asyncio.Task[None] | None = None
        self._pending_jpeg: bytes | None = None
        self._last_frame_at = 0.0
        self._started_at: float | None = None
        self._stats: dict[str, Any] = {
            "clients": 0,
            "frames_accepted": 0,
            "frames_broadcast": 0,
            "frames_delivered": 0,
            "frames_dropped_rate": 0,
            "frames_dropped_queue": 0,
            "frames_rejected": 0,
            "control_signals": 0,
            "control_errors": 0,
            "last_error": None,
        }
        self._transport = WebMirrorTransport(
            self.settings,
            status_provider=self.get_status,
            increment=self._increment,
            record_error=self._record_error,
            control_dispatcher=self._on_control_signal,
            connect_callback=self._on_connect,
            client_count_callback=self._set_client_count,
            running_probe=lambda: self.running,
        )
        self.app = self._transport.app

    @property
    def running(self) -> bool:
        return self._running_event.is_set()

    def set_control_handler(self, handler: ControlHandler | None) -> None:
        if handler is not None and not callable(handler):
            raise TypeError("control handler must be callable")
        self._control_handler = handler

    def _increment(self, key: str, amount: int = 1) -> None:
        with self._stats_lock:
            self._stats[key] = int(self._stats.get(key, 0)) + amount

    def _record_error(self, message: str) -> None:
        with self._stats_lock:
            self._stats["last_error"] = message

    def _set_client_count(self, count: int) -> None:
        with self._stats_lock:
            self._stats["clients"] = int(count)

    def get_status(self) -> dict[str, Any]:
        with self._stats_lock:
            status = dict(self._stats)
        started_at = self._started_at
        with self._pending_lock:
            has_pending_frame = self._pending_jpeg is not None
        status.update(
            {
                "running": self.running,
                "host": self.host,
                "port": self.port,
                "configured_port": self.configured_port,
                "has_frame": self._transport.has_frame or has_pending_frame,
                "uptime_seconds": (
                    None if started_at is None else max(0.0, time.monotonic() - started_at)
                ),
            }
        )
        return status

    def _on_connect(self, request: web.Request | None = None) -> None:
        peer = request.remote if request is not None else "unknown"
        logger.info("[WebMirror] client connected: %s", peer)

    def _on_control_signal(self, data: Mapping[str, Any]) -> bool:
        action = str(data.get("action", "")).strip().lower()
        logger.info("[WebMirror] control signal received: %s", action)
        handler = self._control_handler
        if handler is None:
            return True
        try:
            handler(dict(data))
            return True
        except Exception:
            logger.warning("[WebMirror] control handler failed for %s", action, exc_info=True)
            return False

    def push_frame(self, frame: Any) -> bool:
        """Encode and enqueue one frame without blocking network clients."""
        if self._stop_requested.is_set():
            self._increment("frames_rejected")
            return False

        with self._frame_lock:
            now = time.monotonic()
            min_interval = 1.0 / self.settings.max_fps
            if self._last_frame_at and now - self._last_frame_at < min_interval:
                self._increment("frames_dropped_rate")
                return False
            try:
                encoded, jpeg = cv2.imencode(
                    ".jpg",
                    frame,
                    [cv2.IMWRITE_JPEG_QUALITY, self.settings.jpeg_quality],
                )
            except Exception:
                self._increment("frames_rejected")
                logger.warning("[WebMirror] frame encoding failed", exc_info=True)
                return False
            if not encoded:
                self._increment("frames_rejected")
                logger.warning("[WebMirror] OpenCV rejected a frame during JPEG encoding")
                return False

            payload = jpeg.tobytes()
            if len(payload) > self.settings.max_frame_bytes:
                self._increment("frames_rejected")
                logger.warning(
                    "[WebMirror] encoded frame exceeds configured limit: %s > %s",
                    len(payload),
                    self.settings.max_frame_bytes,
                )
                return False
            self._last_frame_at = now

        with self._pending_lock:
            self._pending_jpeg = payload
        self._increment("frames_accepted")
        loop = self._loop
        if loop is not None and self.running:
            try:
                loop.call_soon_threadsafe(self._transport.enqueue_frame, payload)
            except RuntimeError:
                self._increment("frames_rejected")
                return False
        return True

    async def _serve(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._async_stop = asyncio.Event()
        self._transport.start_runtime()
        runner = web.AppRunner(
            self.app,
            access_log=logger if self.settings.access_log else None,
        )
        runner_ready = False
        try:
            await runner.setup()
            runner_ready = True
            site = web.TCPSite(runner, host=self.host, port=self.configured_port)
            await site.start()
            sockets = tuple(site._server.sockets if site._server is not None else ())
            if not sockets:
                raise RuntimeError("web mirror server started without a listening socket")
            self.port = int(sockets[0].getsockname()[1])
            self._started_at = time.monotonic()
            self._running_event.set()
            self._ready_event.set()
            self._broadcaster_task = asyncio.create_task(
                self._transport.broadcast_frames(),
                name="WebMirrorBroadcaster",
            )
            with self._pending_lock:
                pending = self._pending_jpeg
            if pending is not None:
                self._transport.enqueue_frame(pending)
            if self._stop_requested.is_set():
                self._async_stop.set()

            logger.info("[WebMirror] listening on http://%s:%s", self.host, self.port)
            await self._async_stop.wait()
        finally:
            await self._cleanup_runtime(runner, runner_ready=runner_ready)

    async def _cleanup_runtime(self, runner: web.AppRunner, *, runner_ready: bool) -> None:
        self._running_event.clear()
        try:
            await self._transport.close_clients()
        finally:
            self._transport.signal_broadcaster_stop()
            try:
                if self._broadcaster_task is not None:
                    with contextlib.suppress(asyncio.CancelledError):
                        await self._broadcaster_task
            finally:
                try:
                    if runner_ready:
                        await runner.cleanup()
                finally:
                    self._transport.stop_runtime()
                    self._broadcaster_task = None
                    self._async_stop = None
                    self._loop = None

    def run(self) -> None:
        try:
            asyncio.run(self._serve())
        except BaseException as exc:
            self._startup_error = exc
            self._record_error(str(exc))
            self._ready_event.set()
            logger.exception("[WebMirror] server failed")
        finally:
            self._running_event.clear()
            self._stop_requested.set()
            self._ready_event.set()
            self._stopped_event.set()

    def start(self) -> None:
        with self._lifecycle_lock:
            if self._stop_requested.is_set():
                raise RuntimeError("a stopped WebMirrorServer cannot be started")
            if self._start_called:
                if self.is_alive():
                    return
                raise RuntimeError("a stopped WebMirrorServer cannot be restarted")
            self._start_called = True
            super().start()

    def wait_until_ready(self, timeout: float | None = None) -> None:
        wait_timeout = self.settings.startup_timeout_sec if timeout is None else float(timeout)
        if wait_timeout <= 0:
            raise ValueError("startup wait timeout must be greater than zero")
        if not self._ready_event.wait(wait_timeout):
            raise TimeoutError(f"web mirror did not start within {wait_timeout:.3f} seconds")
        if self._startup_error is not None:
            raise RuntimeError("web mirror startup failed") from self._startup_error
        if not self.running:
            raise RuntimeError("web mirror stopped before becoming ready")

    def start_and_wait(self, timeout: float | None = None) -> "WebMirrorServer":
        self.start()
        try:
            self.wait_until_ready(timeout)
        except Exception:
            self.stop()
            raise
        return self

    def stop(self, timeout: float | None = None) -> bool:
        wait_timeout = self.settings.shutdown_timeout_sec if timeout is None else float(timeout)
        if wait_timeout <= 0:
            raise ValueError("shutdown wait timeout must be greater than zero")

        self._stop_requested.set()
        loop = self._loop
        stop_event = self._async_stop
        if loop is not None and stop_event is not None:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(stop_event.set)

        if not self._start_called:
            self._stopped_event.set()
            return True
        if threading.current_thread() is self:
            return False

        self.join(wait_timeout)
        clean = not self.is_alive()
        if not clean:
            logger.warning("[WebMirror] server did not stop within %.3f seconds", wait_timeout)
        return clean

    close = stop

    def __enter__(self) -> "WebMirrorServer":
        return self.start_and_wait()

    def __exit__(self, *_args: Any) -> None:
        self.stop()


_server: WebMirrorServer | None = None
_server_lock = threading.RLock()


def _assert_compatible_singleton(
    server: WebMirrorServer,
    *,
    port: int | None,
    host: str | None,
    cfg: Any,
) -> None:
    if host is not None and str(host).strip() != server.host:
        raise RuntimeError("web mirror singleton is already bound to a different host")
    if port is not None and int(port) != server.configured_port:
        raise RuntimeError("web mirror singleton is already bound to a different port")
    if cfg is not None and cfg is not server._cfg:
        raise RuntimeError("web mirror singleton is already using a different config object")


def get_web_mirror(
    port: int | None = None,
    host: str | None = None,
    cfg: Any = None,
) -> WebMirrorServer:
    """Return the process singleton, starting it before publishing the reference."""
    global _server
    with _server_lock:
        server = _server
        if server is not None and (server.is_alive() or server.running):
            _assert_compatible_singleton(server, port=port, host=host, cfg=cfg)
            server.wait_until_ready()
            return server

        candidate = WebMirrorServer(port=port, host=host, cfg=cfg)
        _server = candidate
        try:
            candidate.start_and_wait()
        except Exception:
            _server = None
            raise
        return candidate


def stop_web_mirror(timeout: float | None = None) -> bool:
    """Stop and clear the process singleton."""
    global _server
    with _server_lock:
        server = _server
        _server = None
    return True if server is None else server.stop(timeout)


__all__ = [
    "ControlHandler",
    "WebMirrorServer",
    "get_web_mirror",
    "stop_web_mirror",
]
