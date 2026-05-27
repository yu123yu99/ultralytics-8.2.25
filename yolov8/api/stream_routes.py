#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Realtime websocket routes for the local API server."""

import uuid
from typing import Any


_DEFAULT_CONF = 0.25
_DEFAULT_IOU = 0.45
_DEFAULT_CLIENT_ID_PREFIX = "client"
_CLOSE_UNSUPPORTED_DATA = 1003
_CLOSE_POLICY_VIOLATION = 1008
_CLOSE_INTERNAL_ERROR = 1011


def _config_get(config: Any, key: str, default: Any) -> Any:
    if config is None or not hasattr(config, "get"):
        return default
    return config.get(key, default)


def _payload_dict(payload: Any, name: str) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError(f"{name} must be a JSON object")
    return payload


def _text_field(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _threshold(value: Any, name: str) -> float:
    try:
        threshold = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number between 0 and 1") from exc
    if threshold < 0.0 or threshold > 1.0:
        raise ValueError(f"{name} must be a number between 0 and 1")
    return threshold


def _threshold_from_config(config: Any, key: str, default: float) -> float:
    try:
        return _threshold(_config_get(config, key, default), key)
    except ValueError:
        return default


def _threshold_from_payload(payload: dict[str, Any], key: str, current: float) -> float:
    if key not in payload or payload[key] is None:
        return current
    return _threshold(payload[key], key)


def _initial_stream_settings(payload: dict[str, Any], config: Any) -> tuple[str, float, float]:
    fallback_model = _config_get(
        config,
        "model.paths.predict",
        _config_get(config, "model.path", None),
    )
    model_path = _text_field(payload.get("model_path", fallback_model), "model_path")
    conf = _threshold_from_payload(
        payload,
        "conf",
        _threshold_from_config(config, "prediction.conf", _DEFAULT_CONF),
    )
    iou = _threshold_from_payload(
        payload,
        "iou",
        _threshold_from_config(config, "prediction.iou", _DEFAULT_IOU),
    )
    return model_path, conf, iou


def _client_id(config: Any) -> str:
    prefix = str(_config_get(config, "api.stream_client_id_prefix", _DEFAULT_CLIENT_ID_PREFIX)).strip()
    return f"{prefix or _DEFAULT_CLIENT_ID_PREFIX}_{uuid.uuid4().hex}"


async def _close_websocket_safely(websocket: Any, *, code: int, reason: str, logger: Any) -> None:
    try:
        await websocket.close(code=code, reason=reason)
    except (ConnectionError, RuntimeError, AttributeError) as close_error:
        logger.debug("websocket close failed and was ignored: %s", close_error)


def register_stream_routes(app, deps) -> None:
    from fastapi import WebSocket, WebSocketDisconnect

    @app.websocket("/ws/detect/stream")
    async def websocket_detect_stream(websocket: WebSocket):
        if not deps.websocket_available:
            await _close_websocket_safely(
                websocket,
                code=_CLOSE_UNSUPPORTED_DATA,
                reason="WebSocket not available",
                logger=deps.logger,
            )
            return

        processor = None
        client_id = None

        try:
            from yolov8.utils.api.realtime_stream_api import create_realtime_stream_processor

            await websocket.accept()
            config = deps.get_config()

            try:
                config_data = _payload_dict(await websocket.receive_json(), "initial stream config")
                model_path, conf, iou = _initial_stream_settings(config_data, config)
            except ValueError as exc:
                await _close_websocket_safely(
                    websocket,
                    code=_CLOSE_POLICY_VIOLATION,
                    reason=str(exc),
                    logger=deps.logger,
                )
                return

            processor = create_realtime_stream_processor(model_path, deps.logger)
            client_id = _client_id(config)
            await processor.connect(websocket, client_id, accept=False)

            try:
                while True:
                    try:
                        data = _payload_dict(await websocket.receive_json(), "stream message")
                    except ValueError as exc:
                        await websocket.send_json({"success": False, "error": str(exc)})
                        continue

                    message_type = data.get("type")
                    if message_type == "frame":
                        frame_data = data.get("frame")
                        if not isinstance(frame_data, str) or not frame_data:
                            await websocket.send_json(
                                {"success": False, "error": "frame must be a non-empty string"}
                            )
                            continue

                        result = await processor.process_frame(
                            client_id=client_id,
                            frame_data=frame_data,
                            conf=conf,
                            iou=iou,
                        )
                        if result:
                            await websocket.send_json(result)
                    elif message_type == "config":
                        try:
                            conf = _threshold_from_payload(data, "conf", conf)
                            iou = _threshold_from_payload(data, "iou", iou)
                        except ValueError as exc:
                            await websocket.send_json({"success": False, "error": str(exc)})
                    elif message_type == "close":
                        break
                    else:
                        await websocket.send_json({"success": False, "error": "unsupported message type"})
            except WebSocketDisconnect:
                deps.logger.info("websocket client disconnected: %s", client_id)
            finally:
                await processor.disconnect(client_id)
        except Exception as exc:
            deps.logger.error("websocket stream processing failed: %s", exc)
            await _close_websocket_safely(
                websocket,
                code=_CLOSE_INTERNAL_ERROR,
                reason=str(exc),
                logger=deps.logger,
            )
