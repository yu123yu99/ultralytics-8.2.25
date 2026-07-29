from __future__ import annotations

import asyncio
import threading

import aiohttp
import cv2
import numpy as np
import pytest

from yolov8.utils.api.web_mirror import WebMirrorServer


def _config(**overrides):
    values = {
        "host": "127.0.0.1",
        "port": 0,
        "jpeg_quality": 90,
        "max_fps": 1000.0,
        "max_clients": 4,
        "max_frame_bytes": 1048576,
        "control_message_max_bytes": 1024,
        "startup_timeout_sec": 3.0,
        "shutdown_timeout_sec": 3.0,
        "broadcast_timeout_sec": 1.0,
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


async def _receive_mjpeg_frame(response: aiohttp.ClientResponse) -> bytes:
    payload = await asyncio.wait_for(response.content.readuntil(b"\xff\xd9\r\n"), timeout=3.0)
    start = payload.index(b"\xff\xd8")
    end = payload.rindex(b"\xff\xd9") + 2
    return payload[start:end]


def test_real_websocket_and_multi_client_mjpeg_broadcast() -> None:
    controls = []
    server = WebMirrorServer(
        cfg=_config(),
        control_handler=lambda payload: controls.append(payload),
    ).start_and_wait()

    async def _exercise() -> None:
        base_url = f"http://127.0.0.1:{server.port}"
        async with aiohttp.ClientSession() as session:
            async with session.get(f"{base_url}/") as response:
                page = await response.text()
                assert response.status == 200
                assert "cdn." not in page
                assert 'new WebSocket' in page
                assert "YOLOSHOW 实时镜像" in page
                assert response.headers["X-Frame-Options"] == "DENY"
            async with session.get(f"{base_url}/favicon.ico") as response:
                assert response.status == 204

            async with session.get(f"{base_url}/health") as response:
                health = await response.json()
                assert response.status == 200
                assert health["running"] is True
                assert health["port"] == server.port

            websocket = await session.ws_connect(f"{base_url}/ws")
            ready = await websocket.receive_json(timeout=3.0)
            assert ready == {"type": "ready", "clients": 1}

            stream_a = await session.get(f"{base_url}/video_feed")
            stream_b = await session.get(f"{base_url}/video_feed")
            assert stream_a.status == stream_b.status == 200

            frame = np.zeros((24, 32, 3), dtype=np.uint8)
            frame[:, :, 1] = 180
            assert server.push_frame(frame) is True

            websocket_frame = await websocket.receive(timeout=3.0)
            assert websocket_frame.type == aiohttp.WSMsgType.BINARY
            mjpeg_a, mjpeg_b = await asyncio.gather(
                _receive_mjpeg_frame(stream_a),
                _receive_mjpeg_frame(stream_b),
            )
            assert mjpeg_a == mjpeg_b == websocket_frame.data
            decoded = cv2.imdecode(np.frombuffer(websocket_frame.data, dtype=np.uint8), cv2.IMREAD_COLOR)
            assert decoded.shape[:2] == (24, 32)

            await websocket.send_json({"type": "control", "action": "pause"})
            assert await websocket.receive_json(timeout=3.0) == {
                "type": "control_ack",
                "action": "pause",
            }
            await websocket.send_json({"type": "control", "action": "delete"})
            error = await websocket.receive_json(timeout=3.0)
            assert error["type"] == "error"
            assert "unsupported" in error["error"]
            await websocket.send_str("{bad")
            assert (await websocket.receive_json(timeout=3.0))["error"] == "invalid JSON"
            await websocket.send_json([])
            assert "must be an object" in (await websocket.receive_json(timeout=3.0))["error"]
            await websocket.send_bytes(b"not-a-control-message")
            assert "binary control" in (await websocket.receive_json(timeout=3.0))["error"]

            async with session.get(f"{base_url}/health") as response:
                health = await response.json()
                assert health["clients"] == 3
                assert health["frames_broadcast"] >= 1
                assert health["frames_delivered"] >= 3
                assert health["control_signals"] == 1
                assert health["control_errors"] == 4

            stream_a.close()
            stream_b.close()
            await websocket.close()

    try:
        asyncio.run(_exercise())
        assert controls == [{"type": "control", "action": "pause"}]
    finally:
        assert server.stop()

    assert not server.is_alive()
    assert not [thread.name for thread in threading.enumerate() if thread.name.startswith("WebMirror")]


def test_real_authentication_origin_and_client_limit(monkeypatch) -> None:
    monkeypatch.setenv("TEST_WEB_MIRROR_TOKEN", "integration-secret")
    server = WebMirrorServer(cfg=_config(max_clients=1)).start_and_wait()

    async def _exercise() -> None:
        base_url = f"http://127.0.0.1:{server.port}"
        token_url = f"{base_url}/ws?token=integration-secret"
        async with aiohttp.ClientSession() as session:
            async with session.get(f"{base_url}/health") as response:
                assert response.status == 401
                assert response.headers["WWW-Authenticate"] == "Bearer"
            async with session.get(
                f"{base_url}/health",
                headers={"Authorization": "Bearer integration-secret"},
            ) as response:
                assert response.status == 200
            async with session.get(f"{base_url}/health?token=integration-secret") as response:
                assert response.status == 200
            async with session.get(f"{base_url}/video_feed") as response:
                assert response.status == 401
            async with session.get(
                f"{base_url}/video_feed?token=integration-secret",
                headers={"Origin": "https://untrusted.example"},
            ) as response:
                assert response.status == 403

            with pytest.raises(aiohttp.WSServerHandshakeError) as unauthorized:
                await session.ws_connect(f"{base_url}/ws")
            assert unauthorized.value.status == 401

            with pytest.raises(aiohttp.WSServerHandshakeError) as rejected_origin:
                await session.ws_connect(
                    token_url,
                    headers={"Origin": "https://untrusted.example"},
                )
            assert rejected_origin.value.status == 403

            websocket = await session.ws_connect(token_url)
            await websocket.receive_json(timeout=3.0)
            with pytest.raises(aiohttp.WSServerHandshakeError) as client_limit:
                await session.ws_connect(token_url)
            assert client_limit.value.status == 503
            async with session.get(f"{base_url}/video_feed?token=integration-secret") as response:
                assert response.status == 503
            await websocket.close()

    try:
        asyncio.run(_exercise())
    finally:
        assert server.stop()


def test_pending_frame_is_replayed_and_shutdown_closes_active_clients() -> None:
    server = WebMirrorServer(cfg=_config())
    frame = np.full((12, 18, 3), 90, dtype=np.uint8)
    assert server.push_frame(frame) is True
    server.start_and_wait()

    async def _exercise() -> None:
        base_url = f"http://127.0.0.1:{server.port}"
        async with aiohttp.ClientSession() as session:
            websocket = await session.ws_connect(f"{base_url}/ws")
            assert (await websocket.receive_json(timeout=3.0))["type"] == "ready"
            replayed = await websocket.receive(timeout=3.0)
            assert replayed.type == aiohttp.WSMsgType.BINARY

            stream = await session.get(f"{base_url}/video_feed")
            mjpeg = await _receive_mjpeg_frame(stream)
            assert mjpeg == replayed.data

            assert await asyncio.to_thread(server.stop)
            closed = await websocket.receive(timeout=3.0)
            assert closed.type in {
                aiohttp.WSMsgType.CLOSE,
                aiohttp.WSMsgType.CLOSING,
                aiohttp.WSMsgType.CLOSED,
            }
            stream.close()

    asyncio.run(_exercise())
    assert not server.is_alive()
