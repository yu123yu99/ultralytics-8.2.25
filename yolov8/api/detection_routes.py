#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Detection routes for the local API server."""

import asyncio
import base64
import binascii
import os
import tempfile
from typing import Any, Dict, List, Optional

from fastapi import HTTPException

from yolov8.api.response_models import BatchDetectionResponse, VideoDetectionResponse
from yolov8.api.route_utils import (
    build_error_responses,
    log_and_raise_http_error,
    require_permission,
    success_response,
)


_DEFAULT_CONF = 0.25
_DEFAULT_IOU = 0.45
_DEFAULT_IMGSZ = 640
_DEFAULT_MAX_DETECTION_UPLOAD_BYTES = 50 * 1024 * 1024


def _config_get(config: Any, key: str, default: Any) -> Any:
    if config is None or not hasattr(config, "get"):
        return default
    return config.get(key, default)


def _max_detection_upload_bytes(config: Any) -> int:
    value = _config_get(
        config,
        "api.max_detection_upload_bytes",
        _DEFAULT_MAX_DETECTION_UPLOAD_BYTES,
    )
    try:
        limit = int(value)
    except (TypeError, ValueError):
        return _DEFAULT_MAX_DETECTION_UPLOAD_BYTES
    return limit if limit > 0 else _DEFAULT_MAX_DETECTION_UPLOAD_BYTES


def _threshold(value: Any, name: str) -> float:
    try:
        threshold = float(value)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"{name} must be a number between 0 and 1") from exc
    if threshold < 0.0 or threshold > 1.0:
        raise HTTPException(status_code=400, detail=f"{name} must be a number between 0 and 1")
    return threshold


def _image_size(value: Any) -> int:
    try:
        imgsz = int(value)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="imgsz must be a positive integer") from exc
    if imgsz <= 0:
        raise HTTPException(status_code=400, detail="imgsz must be a positive integer")
    return imgsz


def _optional_text(value: Any, name: str) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str):
        raise HTTPException(status_code=400, detail=f"{name} must be a string")
    return value


def _validate_detection_params(conf: Any, iou: Any, imgsz: Any = _DEFAULT_IMGSZ) -> tuple[float, float, int]:
    return _threshold(conf, "conf"), _threshold(iou, "iou"), _image_size(imgsz)


def _validate_payload_size(data: bytes, name: str, max_bytes: int) -> None:
    if not data:
        raise HTTPException(status_code=400, detail=f"{name} must not be empty")
    if len(data) > max_bytes:
        raise HTTPException(status_code=413, detail=f"{name} exceeds the configured upload limit")


def _decode_base64_image(base64_str: Any, max_bytes: int) -> bytes:
    if not isinstance(base64_str, str) or not base64_str.strip():
        raise HTTPException(status_code=400, detail="image must be a non-empty base64 string")

    payload = base64_str.split(",", 1)[1] if "," in base64_str else base64_str
    try:
        image_data = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail="image must contain valid base64 data") from exc

    _validate_payload_size(image_data, "image", max_bytes)
    return image_data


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
        file: UploadFile = File(...),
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
            deps.check_oom_protection()

            runtime = getattr(deps, "runtime", None)
            in_queue = False
            if runtime is not None:
                max_queue = _config_get(config, "api.max_queue_requests", 10)
                if max_queue > 0 and not runtime.try_increment_detect_queue(max_queue):
                    raise HTTPException(
                        status_code=503,
                        detail="推理服务繁忙，排队人数已满，请稍后再试"
                    )
                in_queue = True

            try:
                async with deps.get_detect_semaphore():
                    image_data = await file.read()
                    _validate_payload_size(image_data, "image", _max_detection_upload_bytes(config))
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
            finally:
                if in_queue and runtime is not None:
                    runtime.decrement_detect_queue()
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
                raise HTTPException(status_code=400, detail="request body must be a JSON object")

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

            runtime = getattr(deps, "runtime", None)
            in_queue = False
            if runtime is not None:
                max_queue = _config_get(config, "api.max_queue_requests", 10)
                if max_queue > 0 and not runtime.try_increment_detect_queue(max_queue):
                    raise HTTPException(
                        status_code=503,
                        detail="推理服务繁忙，排队人数已满，请稍后再试"
                    )
                in_queue = True

            try:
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
            finally:
                if in_queue and runtime is not None:
                    runtime.decrement_detect_queue()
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
        files: List[UploadFile] = File(...),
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
            deps.check_oom_protection()

            runtime = getattr(deps, "runtime", None)
            in_queue = False
            if runtime is not None:
                max_queue = _config_get(config, "api.max_queue_requests", 10)
                if max_queue > 0 and not runtime.try_increment_detect_queue(max_queue):
                    raise HTTPException(
                        status_code=503,
                        detail="推理服务繁忙，排队人数已满，请稍后再试"
                    )
                in_queue = True

            try:
                async with deps.get_detect_semaphore():
                    model = deps.get_model(model_path)
                    results = []

                    for file in files:
                        try:
                            image_data = await file.read()
                            _validate_payload_size(image_data, "image", max_bytes)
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
            finally:
                if in_queue and runtime is not None:
                    runtime.decrement_detect_queue()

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
        file: UploadFile = File(...),
        model_path: Optional[str] = None,
        conf: float = _DEFAULT_CONF,
        iou: float = _DEFAULT_IOU,
    ):
        require_permission(deps, request, "detect")

        tmp_path = None
        try:
            config = deps.get_config()
            conf = _threshold(conf, "conf")
            iou = _threshold(iou, "iou")
            model_path = _optional_text(model_path, "model_path")
            deps.check_oom_protection()

            # 引入流式写入防 OOM，分块从 UploadFile 读取并写入磁盘
            max_bytes = _max_detection_upload_bytes(config)
            total_bytes = 0
            
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_file:
                while True:
                    chunk = await file.read(1024 * 1024)  # 每次读取 1MB
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        tmp_file.close()
                        try:
                            os.unlink(tmp_file.name)
                        except Exception:
                            pass
                        raise HTTPException(status_code=413, detail="video exceeds the configured upload limit")
                    tmp_file.write(chunk)
                tmp_path = tmp_file.name

            runtime = getattr(deps, "runtime", None)
            in_queue = False
            if runtime is not None:
                max_queue = _config_get(config, "api.max_queue_requests", 10)
                if max_queue > 0 and not runtime.try_increment_detect_queue(max_queue):
                    raise HTTPException(
                        status_code=503,
                        detail="推理服务繁忙，排队人数已满，请稍后再试"
                    )
                in_queue = True

            try:
                async with deps.get_detect_semaphore():
                    model = deps.get_model(model_path)
                    params = deps.build_inference_params(config, conf=conf, iou=iou)
                    results = await asyncio.to_thread(
                        model.predict_raw,
                        source=tmp_path,
                        conf=params["conf"],
                        iou=params["iou"],
                        imgsz=params["imgsz"],
                        device=params["device"],
                        half=params["half"],
                        save=True,
                        verbose=False,
                    )
            finally:
                if in_queue and runtime is not None:
                    runtime.decrement_detect_queue()

            return success_response(
                message="video detection completed",
                results_path=str(results[0].save_dir) if results else None,
            )
        except HTTPException:
            raise
        except Exception as exc:
            log_and_raise_http_error(deps.logger, "video detection failed", exc)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)
