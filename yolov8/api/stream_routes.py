#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Realtime websocket routes for the local API server."""

import asyncio
import math
import uuid
from typing import Any

from yolov8.api.inference_admission import (
    InferenceQueueFullError,
    inference_queue_slot,
)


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
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number between 0 and 1")
    try:
        threshold = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number between 0 and 1") from exc
    if not math.isfinite(threshold) or threshold < 0.0 or threshold > 1.0:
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


def _initial_stream_settings(
    payload: dict[str, Any], config: Any
) -> tuple[str, float, float]:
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
    prefix = str(
        _config_get(config, "api.stream_client_id_prefix", _DEFAULT_CLIENT_ID_PREFIX)
    ).strip()
    return f"{prefix or _DEFAULT_CLIENT_ID_PREFIX}_{uuid.uuid4().hex}"


def _positive_config_number(config: Any, key: str) -> float:
    value = _config_get(config, key, None)
    if isinstance(value, bool):
        raise ValueError(f"{key} must be a positive number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be a positive number") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{key} must be a positive number")
    return number


def _positive_config_int(config: Any, key: str) -> int:
    value = _config_get(config, key, None)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{key} must be a positive integer")
    return value


def _frame_within_limit(frame_data: str, max_bytes: int) -> bool:
    payload = frame_data.split(",", 1)[1] if "," in frame_data else frame_data
    return len(payload) <= ((max_bytes + 2) // 3) * 4


def _websocket_authorized(deps: Any, websocket: Any) -> bool:
    get_middleware = getattr(deps, "get_api_middleware", None)
    middleware = get_middleware() if callable(get_middleware) else None
    if middleware is None:
        return True
    auth_info = middleware.check_auth(websocket)
    if auth_info is None or not middleware.check_permission(auth_info, "detect"):
        return False
    identifier = middleware.get_client_identifier(websocket)
    return middleware.check_rate_limit(identifier)


async def _close_websocket_safely(
    websocket: Any, *, code: int, reason: str, logger: Any
) -> None:
    try:
        await websocket.close(code=code, reason=reason)
    except (ConnectionError, RuntimeError, AttributeError) as close_error:
        logger.debug("websocket close failed and was ignored: %s", close_error)


async def _process_frame_with_limits(
    deps: Any,
    processor: Any,
    *,
    client_id: str,
    frame_data: str,
    conf: float,
    iou: float,
    config: Any,
) -> dict[str, Any]:
    runtime = getattr(deps, "runtime", None)
    try:
        with inference_queue_slot(runtime, config):
            check_oom = getattr(deps, "check_oom_protection", None)
            if callable(check_oom):
                try:
                    check_oom()
                except Exception:
                    deps.logger.warning(
                        "stream inference rejected by resource protection",
                        exc_info=True,
                    )
                    return {
                        "success": False,
                        "error": "inference service is temporarily unavailable",
                    }

            get_semaphore = getattr(deps, "get_detect_semaphore", None)
            semaphore = get_semaphore() if callable(get_semaphore) else None
            if semaphore is None:
                return await processor.process_frame(
                    client_id=client_id,
                    frame_data=frame_data,
                    conf=conf,
                    iou=iou,
                )
            async with semaphore:
                return await processor.process_frame(
                    client_id=client_id,
                    frame_data=frame_data,
                    conf=conf,
                    iou=iou,
                )
    except InferenceQueueFullError:
        return {"success": False, "error": "inference queue is full"}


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
            from yolov8.utils.api.realtime_stream_api import (
                create_realtime_stream_processor,
            )

            if not _websocket_authorized(deps, websocket):
                await _close_websocket_safely(
                    websocket,
                    code=_CLOSE_POLICY_VIOLATION,
                    reason="authentication or rate limit rejected",
                    logger=deps.logger,
                )
                return

            await websocket.accept()
            config = deps.get_config()
            idle_timeout = _positive_config_number(
                config,
                "api.stream_idle_timeout_sec",
            )
            max_frame_bytes = _positive_config_int(
                config,
                "api.max_stream_frame_bytes",
            )

            try:
                config_data = _payload_dict(
                    await asyncio.wait_for(
                        websocket.receive_json(),
                        timeout=idle_timeout,
                    ),
                    "initial stream config",
                )
                model_path, conf, iou = _initial_stream_settings(config_data, config)
            except (ValueError, asyncio.TimeoutError, TimeoutError) as exc:
                await _close_websocket_safely(
                    websocket,
                    code=_CLOSE_POLICY_VIOLATION,
                    reason=str(exc) or "initial stream config timed out",
                    logger=deps.logger,
                )
                return

            processor = create_realtime_stream_processor(
                model_path,
                deps.logger,
                config=config,
                model_loader=deps.get_model,
                image_processor=deps.process_image,
                release_model_on_close=False,
            )
            client_id = _client_id(config)
            await processor.connect(websocket, client_id, accept=False)

            try:
                while True:
                    try:
                        data = _payload_dict(
                            await asyncio.wait_for(
                                websocket.receive_json(),
                                timeout=idle_timeout,
                            ),
                            "stream message",
                        )
                    except (asyncio.TimeoutError, TimeoutError):
                        await _close_websocket_safely(
                            websocket,
                            code=_CLOSE_POLICY_VIOLATION,
                            reason="stream connection idle timeout",
                            logger=deps.logger,
                        )
                        break
                    except ValueError as exc:
                        await websocket.send_json({"success": False, "error": str(exc)})
                        continue

                    message_type = data.get("type")
                    if message_type == "frame":
                        frame_data = data.get("frame")
                        if not isinstance(frame_data, str) or not frame_data:
                            await websocket.send_json(
                                {
                                    "success": False,
                                    "error": "frame must be a non-empty string",
                                }
                            )
                            continue
                        if not _frame_within_limit(frame_data, max_frame_bytes):
                            await websocket.send_json(
                                {
                                    "success": False,
                                    "error": "frame exceeds the configured size limit",
                                }
                            )
                            continue

                        result = await _process_frame_with_limits(
                            deps,
                            processor,
                            client_id=client_id,
                            frame_data=frame_data,
                            conf=conf,
                            iou=iou,
                            config=config,
                        )
                        if result:
                            await websocket.send_json(result)
                    elif message_type == "config":
                        try:
                            conf = _threshold_from_payload(data, "conf", conf)
                            iou = _threshold_from_payload(data, "iou", iou)
                        except ValueError as exc:
                            await websocket.send_json(
                                {"success": False, "error": str(exc)}
                            )
                    elif message_type == "close":
                        break
                    else:
                        await websocket.send_json(
                            {"success": False, "error": "unsupported message type"}
                        )
            except WebSocketDisconnect:
                deps.logger.info("websocket client disconnected: %s", client_id)
            finally:
                await processor.disconnect(client_id)
        except Exception as exc:
            deps.logger.error("websocket stream processing failed: %s", exc)
            await _close_websocket_safely(
                websocket,
                code=_CLOSE_INTERNAL_ERROR,
                reason="stream processing failed",
                logger=deps.logger,
            )
        finally:
            if processor is not None:
                await processor.close()
