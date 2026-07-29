#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Detection routes for the local API server."""

import asyncio
import base64
import binascii
from contextlib import contextmanager
import math
import os
from pathlib import Path
from typing import Annotated, Any, Dict, List, Optional

from fastapi import HTTPException

from yolov8.api.inference_admission import (
    InferenceQueueFullError,
    inference_queue_slot,
)
from yolov8.api.response_models import BatchDetectionResponse, VideoDetectionResponse
from yolov8.api.route_utils import (
    build_error_responses,
    log_and_raise_http_error,
    require_permission,
    success_response,
)
from yolov8.api.upload_persistence import (
    create_temporary_upload,
    remove_temporary_upload,
)
from yolov8.utils.common.filesystem_retry import load_filesystem_retry_settings


_DEFAULT_CONF = 0.25
_DEFAULT_IOU = 0.45
_DEFAULT_IMGSZ = 640


def _config_get(config: Any, key: str, default: Any) -> Any:
    if config is None or not hasattr(config, "get"):
        return default
    return config.get(key, default)


def _positive_config_int(config: Any, key: str) -> int:
    value = _config_get(config, key, None)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{key} must be a positive integer")
    return value


def _max_detection_upload_bytes(config: Any) -> int:
    return _positive_config_int(config, "api.max_detection_upload_bytes")


@contextmanager
def _detection_queue_slot(deps: Any, config: Any):
    try:
        with inference_queue_slot(getattr(deps, "runtime", None), config):
            yield
    except InferenceQueueFullError as exc:
        raise HTTPException(
            status_code=503,
            detail="推理服务繁忙，排队人数已满，请稍后再试",
        ) from exc


def _threshold(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise HTTPException(
            status_code=400,
            detail=f"{name} must be a finite number between 0 and 1",
        )
    try:
        threshold = float(value)
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=400,
            detail=f"{name} must be a finite number between 0 and 1",
        ) from exc
    if not math.isfinite(threshold) or threshold < 0.0 or threshold > 1.0:
        raise HTTPException(
            status_code=400,
            detail=f"{name} must be a finite number between 0 and 1",
        )
    return threshold


def _image_size(value: Any) -> int:
    if isinstance(value, bool):
        raise HTTPException(status_code=400, detail="imgsz must be a positive integer")
    if isinstance(value, int):
        imgsz = value
    elif isinstance(value, str) and value.strip().isdecimal():
        imgsz = int(value.strip())
    else:
        raise HTTPException(status_code=400, detail="imgsz must be a positive integer")
    if imgsz <= 0:
        raise HTTPException(status_code=400, detail="imgsz must be a positive integer")
    return imgsz


def _optional_text(value: Any, name: str) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str):
        raise HTTPException(status_code=400, detail=f"{name} must be a string")
    return value


def _validate_detection_params(
    conf: Any, iou: Any, imgsz: Any = _DEFAULT_IMGSZ
) -> tuple[float, float, int]:
    return _threshold(conf, "conf"), _threshold(iou, "iou"), _image_size(imgsz)


def _validate_payload_size(data: bytes, name: str, max_bytes: int) -> None:
    if not data:
        raise HTTPException(status_code=400, detail=f"{name} must not be empty")
    if len(data) > max_bytes:
        raise HTTPException(
            status_code=413, detail=f"{name} exceeds the configured upload limit"
        )


def _decode_base64_image(base64_str: Any, max_bytes: int) -> bytes:
    if not isinstance(base64_str, str) or not base64_str.strip():
        raise HTTPException(
            status_code=400, detail="image must be a non-empty base64 string"
        )

    payload = base64_str.split(",", 1)[1] if "," in base64_str else base64_str
    max_encoded_bytes = ((max_bytes + 2) // 3) * 4
    if len(payload) > max_encoded_bytes:
        raise HTTPException(
            status_code=413,
            detail="image exceeds the configured upload limit",
        )
    try:
        image_data = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=400, detail="image must contain valid base64 data"
        ) from exc

    _validate_payload_size(image_data, "image", max_bytes)
    return image_data


async def _read_upload_limited(
    file: Any,
    *,
    max_bytes: int,
    chunk_bytes: int,
    name: str,
) -> bytes:
    payload = bytearray()
    while True:
        chunk = await file.read(chunk_bytes)
        if not chunk:
            break
        payload.extend(chunk)
        if len(payload) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"{name} exceeds the configured upload limit",
            )
    data = bytes(payload)
    _validate_payload_size(data, name, max_bytes)
    return data


def register_detection_routes(app, deps) -> None:
    from fastapi import File, Request, UploadFile

    @app.post(
        "/api/v1/detect/image",
        response_model=deps.detection_response_model,
        responses=build_error_responses(400, 403, 413, 422, 500, 503),
    )
    @app.post(
        "/detect",
        response_model=deps.detection_response_model,
        responses=build_error_responses(400, 403, 413, 422, 500, 503),
    )
    async def detect_image(
        request: Request,
        file: Annotated[UploadFile, File(...)],
        model_path: Optional[str] = None,
        conf: float = _DEFAULT_CONF,
        iou: float = _DEFAULT_IOU,
        imgsz: int = _DEFAULT_IMGSZ,
    ):
        require_permission(deps, request, "detect")

        try:
            config = deps.get_config()
            conf, iou, imgsz = _validate_detection_params(conf, iou, imgsz)
            model_path = _optional_text(model_path, "model_path")
            max_bytes = _max_detection_upload_bytes(config)
            chunk_bytes = _positive_config_int(
                config,
                "api.detection_upload_chunk_bytes",
            )
            deps.check_oom_protection()

            with _detection_queue_slot(deps, config):
                async with deps.get_detect_semaphore():
                    image_data = await _read_upload_limited(
                        file,
                        max_bytes=max_bytes,
                        chunk_bytes=chunk_bytes,
                        name="image",
                    )
                    model = deps.get_model(model_path)
                    result = await asyncio.to_thread(
                        deps.process_image,
                        image_data,
                        model,
                        conf,
                        iou,
                        imgsz,
                    )
                    return deps.detection_response_model(**result)
        except HTTPException:
            raise
        except Exception as exc:
            log_and_raise_http_error(deps.logger, "image detection failed", exc)

    @app.post(
        "/api/v1/detect/image/base64",
        response_model=deps.detection_response_model,
        responses=build_error_responses(400, 403, 413, 422, 500, 503),
    )
    async def detect_image_base64(
        request_data: Dict[str, Any],
        request: Request = None,
    ):
        require_permission(deps, request, "detect", allow_missing_request=True)

        try:
            if not isinstance(request_data, dict):
                raise HTTPException(
                    status_code=400, detail="request body must be a JSON object"
                )

            config = deps.get_config()
            conf, iou, imgsz = _validate_detection_params(
                request_data.get("conf", _DEFAULT_CONF),
                request_data.get("iou", _DEFAULT_IOU),
                request_data.get("imgsz", _DEFAULT_IMGSZ),
            )
            model_path = _optional_text(request_data.get("model_path"), "model_path")
            image_data = _decode_base64_image(
                request_data.get("image"),
                _max_detection_upload_bytes(config),
            )
            deps.check_oom_protection()

            with _detection_queue_slot(deps, config):
                async with deps.get_detect_semaphore():
                    model = deps.get_model(model_path)
                    result = await asyncio.to_thread(
                        deps.process_image,
                        image_data,
                        model,
                        conf,
                        iou,
                        imgsz,
                    )
                    return deps.detection_response_model(**result)
        except HTTPException:
            raise
        except Exception as exc:
            log_and_raise_http_error(deps.logger, "base64 image detection failed", exc)

    @app.post(
        "/api/v1/detect/batch",
        response_model=BatchDetectionResponse,
        responses=build_error_responses(400, 403, 413, 422, 500, 503),
    )
    async def detect_batch(
        request: Request,
        files: Annotated[List[UploadFile], File(...)],
        model_path: Optional[str] = None,
        conf: float = _DEFAULT_CONF,
        iou: float = _DEFAULT_IOU,
        imgsz: int = _DEFAULT_IMGSZ,
    ):
        require_permission(deps, request, "detect")

        try:
            config = deps.get_config()
            conf, iou, imgsz = _validate_detection_params(conf, iou, imgsz)
            model_path = _optional_text(model_path, "model_path")
            max_bytes = _max_detection_upload_bytes(config)
            chunk_bytes = _positive_config_int(
                config,
                "api.detection_upload_chunk_bytes",
            )
            max_batch_files = _positive_config_int(
                config,
                "api.max_detection_batch_files",
            )
            if len(files) > max_batch_files:
                raise HTTPException(
                    status_code=413,
                    detail="batch contains more files than the configured limit",
                )
            deps.check_oom_protection()

            with _detection_queue_slot(deps, config):
                async with deps.get_detect_semaphore():
                    model = deps.get_model(model_path)
                    results = []

                    for file in files:
                        try:
                            image_data = await _read_upload_limited(
                                file,
                                max_bytes=max_bytes,
                                chunk_bytes=chunk_bytes,
                                name="image",
                            )
                            result = await asyncio.to_thread(
                                deps.process_image,
                                image_data,
                                model,
                                conf,
                                iou,
                                imgsz,
                            )
                            result["filename"] = file.filename
                            results.append(result)
                        except Exception as exc:
                            results.append(
                                {
                                    "success": False,
                                    "filename": file.filename,
                                    "error": str(exc),
                                }
                            )
            return success_response(total=len(files), results=results)
        except HTTPException:
            raise
        except Exception as exc:
            log_and_raise_http_error(deps.logger, "batch detection failed", exc)

    @app.post(
        "/api/v1/detect/video",
        response_model=VideoDetectionResponse,
        responses=build_error_responses(400, 403, 413, 422, 500, 503),
    )
    async def detect_video(
        request: Request,
        file: Annotated[UploadFile, File(...)],
        model_path: Optional[str] = None,
        conf: float = _DEFAULT_CONF,
        iou: float = _DEFAULT_IOU,
    ):
        require_permission(deps, request, "detect")

        tmp_path: Path | None = None
        try:
            config = deps.get_config()
            retry_settings = load_filesystem_retry_settings(config)
            conf = _threshold(conf, "conf")
            iou = _threshold(iou, "iou")
            model_path = _optional_text(model_path, "model_path")
            deps.check_oom_protection()

            # 引入流式写入防 OOM，分块从 UploadFile 读取并写入磁盘
            max_bytes = _max_detection_upload_bytes(config)
            chunk_size = _positive_config_int(
                config,
                "api.detection_upload_chunk_bytes",
            )
            total_bytes = 0

            tmp_path = await asyncio.to_thread(
                create_temporary_upload,
                prefix=".video_detection.",
                suffix=".mp4",
                retry_settings=retry_settings,
            )
            handle = None
            try:
                handle = await asyncio.to_thread(tmp_path.open, "wb")
                while True:
                    chunk = await file.read(chunk_size)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail="video exceeds the configured upload limit",
                        )
                    await asyncio.to_thread(handle.write, chunk)
                if total_bytes == 0:
                    raise HTTPException(
                        status_code=400,
                        detail="video must not be empty",
                    )
                await asyncio.to_thread(handle.flush)
                await asyncio.to_thread(os.fsync, handle.fileno())
                await asyncio.to_thread(handle.close)
                handle = None
            finally:
                if handle is not None:
                    try:
                        await asyncio.to_thread(handle.close)
                    except OSError:
                        deps.logger.warning(
                            "Failed to close video upload staging file %s",
                            tmp_path,
                            exc_info=True,
                        )

            with _detection_queue_slot(deps, config):
                async with deps.get_detect_semaphore():
                    model = deps.get_model(model_path)
                    params = deps.build_inference_params(config, conf=conf, iou=iou)
                    results = await asyncio.to_thread(
                        model.predict_raw,
                        source=str(tmp_path),
                        conf=params["conf"],
                        iou=params["iou"],
                        imgsz=params["imgsz"],
                        device=params["device"],
                        half=params["half"],
                        save=True,
                        verbose=False,
                    )

            return success_response(
                message="video detection completed",
                results_path=str(results[0].save_dir) if results else None,
            )
        except HTTPException:
            raise
        except Exception as exc:
            log_and_raise_http_error(deps.logger, "video detection failed", exc)
        finally:
            if tmp_path is not None:
                await asyncio.to_thread(
                    remove_temporary_upload,
                    tmp_path,
                    retry_settings,
                    deps.logger,
                    label="video detection",
                )
