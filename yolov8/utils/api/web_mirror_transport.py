"""aiohttp transport layer for WebMirrorServer."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import logging
from collections.abc import Callable, Mapping
from typing import Any
from urllib.parse import urlsplit

from aiohttp import WSMsgType, web

from yolov8.utils.api.web_mirror_config import WebMirrorSettings
from yolov8.utils.api.web_mirror_template import render_web_mirror_page


logger = logging.getLogger(__name__)

StatusProvider = Callable[[], dict[str, Any]]
Counter = Callable[[str, int], None]
ErrorRecorder = Callable[[str], None]
ControlDispatcher = Callable[[Mapping[str, Any]], bool]
ConnectCallback = Callable[[web.Request | None], None]
ClientCountCallback = Callable[[int], None]
RunningProbe = Callable[[], bool]

_MJPEG_BOUNDARY = b"frame"
_MJPEG_PREFIX = b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
_MJPEG_SUFFIX = b"\r\n\r\n"
_MJPEG_TRAILER = b"\r\n"


class WebMirrorTransport:
    """Own HTTP routes, connected clients, and latest-frame fan-out."""

    def __init__(
        self,
        settings: WebMirrorSettings,
        *,
        status_provider: StatusProvider,
        increment: Counter,
        record_error: ErrorRecorder,
        control_dispatcher: ControlDispatcher,
        connect_callback: ConnectCallback,
        client_count_callback: ClientCountCallback,
        running_probe: RunningProbe,
    ) -> None:
        self.settings = settings
        self._status_provider = status_provider
        self._increment = increment
        self._record_error = record_error
        self._control_dispatcher = control_dispatcher
        self._connect_callback = connect_callback
        self._client_count_callback = client_count_callback
        self._running_probe = running_probe
        self._websocket_clients: set[web.WebSocketResponse] = set()
        self._mjpeg_clients: set[asyncio.Queue[bytes | None]] = set()
        self._latest_jpeg: bytes | None = None
        self._frame_queue: asyncio.Queue[bytes | None] | None = None

        self.app = web.Application(client_max_size=settings.control_message_max_bytes)
        self.app.router.add_get("/", self.handle_index)
        self.app.router.add_get("/favicon.ico", self.handle_favicon)
        self.app.router.add_get("/health", self.handle_health)
        self.app.router.add_get("/video_feed", self.handle_video_feed)
        self.app.router.add_get("/ws", self.handle_websocket)

    @property
    def client_count(self) -> int:
        return len(self._websocket_clients) + len(self._mjpeg_clients)

    @property
    def latest_jpeg(self) -> bytes | None:
        return self._latest_jpeg

    @latest_jpeg.setter
    def latest_jpeg(self, payload: bytes | None) -> None:
        self._latest_jpeg = payload

    @property
    def has_frame(self) -> bool:
        return self._latest_jpeg is not None

    def start_runtime(self) -> None:
        if self._frame_queue is not None:
            raise RuntimeError("web mirror transport runtime is already started")
        self._frame_queue = asyncio.Queue(maxsize=1)

    def stop_runtime(self) -> None:
        self._frame_queue = None

    def _sync_client_count(self) -> None:
        self._client_count_callback(self.client_count)

    def _authorized(self, request: web.Request) -> bool:
        expected = self.settings.auth_token
        if not expected:
            return True
        supplied = request.query.get("token", "")
        authorization = request.headers.get("Authorization", "")
        if authorization.lower().startswith("bearer "):
            supplied = authorization[7:].strip()
        return bool(supplied) and hmac.compare_digest(supplied, expected)

    @staticmethod
    def _same_origin(request: web.Request) -> bool:
        origin = request.headers.get("Origin")
        if not origin:
            return True
        parsed = urlsplit(origin)
        return parsed.scheme in {"http", "https"} and parsed.netloc.lower() == request.host.lower()

    @staticmethod
    def _security_headers() -> dict[str, str]:
        return {
            "Cache-Control": "no-store",
            "Content-Security-Policy": (
                "default-src 'self'; img-src 'self' blob: data:; "
                "connect-src 'self' ws: wss:; script-src 'self' 'unsafe-inline'; "
                "style-src 'self' 'unsafe-inline'; object-src 'none'; base-uri 'none'"
            ),
            "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
            "X-Frame-Options": "DENY",
        }

    def _unauthorized(self) -> web.Response:
        return web.json_response(
            {"error": "authentication required"},
            status=401,
            headers={"WWW-Authenticate": "Bearer", **self._security_headers()},
        )

    async def handle_index(self, _request: web.Request) -> web.Response:
        return web.Response(
            text=render_web_mirror_page(self.settings),
            content_type="text/html",
            charset="utf-8",
            headers=self._security_headers(),
        )

    async def handle_health(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            return self._unauthorized()
        return web.json_response(self._status_provider(), headers=self._security_headers())

    async def handle_favicon(self, _request: web.Request) -> web.Response:
        return web.Response(status=204, headers=self._security_headers())

    def _has_client_capacity(self) -> bool:
        return self.client_count < self.settings.max_clients

    async def handle_video_feed(self, request: web.Request) -> web.StreamResponse:
        if not self._authorized(request):
            return self._unauthorized()
        if not self._same_origin(request):
            return web.json_response({"error": "origin rejected"}, status=403)
        if not self._has_client_capacity():
            return web.json_response({"error": "client limit reached"}, status=503)

        frame_queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=1)
        self._mjpeg_clients.add(frame_queue)
        self._sync_client_count()
        if self._latest_jpeg is not None:
            frame_queue.put_nowait(self._latest_jpeg)

        response = web.StreamResponse(
            headers={
                "Content-Type": f"multipart/x-mixed-replace; boundary={_MJPEG_BOUNDARY.decode('ascii')}",
                "Cache-Control": "no-store, no-cache, must-revalidate",
                "Pragma": "no-cache",
                "X-Content-Type-Options": "nosniff",
            }
        )
        try:
            await response.prepare(request)
            while self._running_probe():
                jpeg = await frame_queue.get()
                if jpeg is None:
                    break
                chunk = (
                    _MJPEG_PREFIX
                    + str(len(jpeg)).encode("ascii")
                    + _MJPEG_SUFFIX
                    + jpeg
                    + _MJPEG_TRAILER
                )
                await response.write(chunk)
        except asyncio.CancelledError:
            raise
        except (ConnectionResetError, BrokenPipeError):
            logger.debug("Web mirror MJPEG client disconnected")
        finally:
            self._mjpeg_clients.discard(frame_queue)
            self._sync_client_count()
            with contextlib.suppress(ConnectionResetError, RuntimeError):
                await response.write_eof()
        return response

    async def handle_websocket(self, request: web.Request) -> web.StreamResponse:
        if not self._authorized(request):
            return self._unauthorized()
        if not self._same_origin(request):
            return web.json_response({"error": "origin rejected"}, status=403)
        if not self._has_client_capacity():
            return web.json_response({"error": "client limit reached"}, status=503)

        websocket = web.WebSocketResponse(
            heartbeat=self.settings.websocket_heartbeat_sec,
            max_msg_size=self.settings.control_message_max_bytes,
            autoping=True,
        )
        await websocket.prepare(request)
        self._websocket_clients.add(websocket)
        self._sync_client_count()
        self._connect_callback(request)
        await websocket.send_json(
            {"type": "ready", "clients": self.client_count},
            dumps=lambda value: json.dumps(value, separators=(",", ":")),
        )
        if self._latest_jpeg is not None:
            await websocket.send_bytes(self._latest_jpeg)

        try:
            async for message in websocket:
                if message.type == WSMsgType.TEXT:
                    await self.handle_control_message(websocket, message.data)
                elif message.type == WSMsgType.ERROR:
                    error = websocket.exception()
                    self._record_error(str(error) if error else "websocket client error")
                    break
                elif message.type == WSMsgType.BINARY:
                    self._increment("control_errors", 1)
                    await websocket.send_json({"type": "error", "error": "binary control is unsupported"})
        finally:
            self._websocket_clients.discard(websocket)
            self._sync_client_count()
        return websocket

    async def handle_control_message(self, websocket: web.WebSocketResponse, raw: str) -> None:
        if len(raw.encode("utf-8")) > self.settings.control_message_max_bytes:
            self._increment("control_errors", 1)
            await websocket.close(code=1009, message=b"control message too large")
            return
        try:
            payload = json.loads(raw)
        except (TypeError, json.JSONDecodeError):
            self._increment("control_errors", 1)
            await websocket.send_json({"type": "error", "error": "invalid JSON"})
            return
        if not isinstance(payload, dict):
            self._increment("control_errors", 1)
            await websocket.send_json({"type": "error", "error": "control payload must be an object"})
            return

        action = str(payload.get("action", "")).strip().lower()
        if action not in self.settings.allowed_control_actions:
            self._increment("control_errors", 1)
            await websocket.send_json({"type": "error", "error": "unsupported control action"})
            return
        payload["action"] = action
        succeeded = await asyncio.to_thread(self._control_dispatcher, payload)
        if succeeded:
            self._increment("control_signals", 1)
            await websocket.send_json({"type": "control_ack", "action": action})
        else:
            self._increment("control_errors", 1)
            await websocket.send_json({"type": "error", "error": "control handler failed"})

    def enqueue_frame(self, payload: bytes) -> bool:
        frame_queue = self._frame_queue
        if frame_queue is None:
            return False
        self._latest_jpeg = payload
        if frame_queue.full():
            with contextlib.suppress(asyncio.QueueEmpty):
                frame_queue.get_nowait()
                self._increment("frames_dropped_queue", 1)
        frame_queue.put_nowait(payload)
        return True

    @staticmethod
    def replace_latest(
        target: asyncio.Queue[bytes | None],
        payload: bytes | None,
    ) -> None:
        if target.full():
            with contextlib.suppress(asyncio.QueueEmpty):
                target.get_nowait()
        target.put_nowait(payload)

    async def broadcast_frames(self) -> None:
        frame_queue = self._frame_queue
        if frame_queue is None:
            return
        while True:
            payload = await frame_queue.get()
            if payload is None:
                return

            for target in tuple(self._mjpeg_clients):
                self.replace_latest(target, payload)

            task_clients: dict[asyncio.Task[None], web.WebSocketResponse] = {}
            for client in tuple(self._websocket_clients):
                if client.closed:
                    self._websocket_clients.discard(client)
                    continue
                task_clients[asyncio.create_task(client.send_bytes(payload))] = client
            delivered = len(self._mjpeg_clients)
            if task_clients:
                done, pending = await asyncio.wait(
                    task_clients,
                    timeout=self.settings.broadcast_timeout_sec,
                )
                for task in pending:
                    task.cancel()
                    self._websocket_clients.discard(task_clients[task])
                for task in done:
                    if task.cancelled() or task.exception() is not None:
                        self._websocket_clients.discard(task_clients[task])
                    else:
                        delivered += 1
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)
                self._sync_client_count()
            self._increment("frames_broadcast", 1)
            self._increment("frames_delivered", delivered)

    def signal_broadcaster_stop(self) -> None:
        if self._frame_queue is not None:
            self.replace_latest(self._frame_queue, None)

    async def close_clients(self) -> None:
        for target in tuple(self._mjpeg_clients):
            self.replace_latest(target, None)
        clients = tuple(self._websocket_clients)
        if clients:
            await asyncio.gather(
                *(client.close(code=1001, message=b"server shutdown") for client in clients),
                return_exceptions=True,
            )
        self._websocket_clients.clear()
        self._sync_client_count()


__all__ = ["WebMirrorTransport"]
