#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Detection routes for the local API server."""

import asyncio
import base64
import os
import tempfile
from typing import Any, Dict, List, Optional

from yolov8.api.response_models import BatchDetectionResponse, VideoDetectionResponse
from yolov8.api.route_utils import (
    build_error_responses,
    log_and_raise_http_error,
    require_permission,
    success_response,
)


def register_detection_routes(app, deps) -> None:
    from fastapi import File, HTTPException, Request, UploadFile

    @app.post(
        "/api/v1/detect/image",
        response_model=deps.detection_response_model,
        responses=build_error_responses(403, 413, 422, 500, 503),
    )
    @app.post(
        "/detect",
        response_model=deps.detection_response_model,
        responses=build_error_responses(403, 413, 422, 500, 503),
    )
    async def detect_image(
        request: Request,
        file: UploadFile = File(...),
        model_path: Optional[str] = None,
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 640,
    ):
        require_permission(deps, request, "detect")

        try:
            deps.check_oom_protection()
            async with deps.get_detect_semaphore():
                image_data = await file.read()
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
            log_and_raise_http_error(deps.logger, "图像检测失败", exc)

    @app.post(
        "/api/v1/detect/image/base64",
        response_model=deps.detection_response_model,
        responses=build_error_responses(400, 403, 422, 500),
    )
    async def detect_image_base64(
        request_data: Dict[str, Any],
        request: Request = None,
    ):
        require_permission(deps, request, "detect", allow_missing_request=True)

        base64_str = request_data.get("image")
        if not base64_str:
            raise HTTPException(status_code=400, detail="未提供图像数据")

        model_path = request_data.get("model_path")
        conf = request_data.get("conf", 0.25)
        iou = request_data.get("iou", 0.45)
        imgsz = request_data.get("imgsz", 640)

        try:
            if "," in base64_str:
                base64_str = base64_str.split(",", 1)[1]

            try:
                image_data = base64.b64decode(base64_str)
            except (ValueError, TypeError) as decode_err:
                raise ValueError(f"非法的 Base64 编码：{decode_err}")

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
            log_and_raise_http_error(deps.logger, "Base64 图像检测失败", exc)

    @app.post(
        "/api/v1/detect/batch",
        response_model=BatchDetectionResponse,
        responses=build_error_responses(403, 422, 500),
    )
    async def detect_batch(
        request: Request,
        files: List[UploadFile] = File(...),
        model_path: Optional[str] = None,
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 640,
    ):
        require_permission(deps, request, "detect")

        try:
            model = deps.get_model(model_path)
            results = []

            for file in files:
                try:
                    image_data = await file.read()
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
        except Exception as exc:
            log_and_raise_http_error(deps.logger, "批量检测失败", exc)

    @app.post(
        "/api/v1/detect/video",
        response_model=VideoDetectionResponse,
        responses=build_error_responses(403, 422, 500),
    )
    async def detect_video(
        request: Request,
        file: UploadFile = File(...),
        model_path: Optional[str] = None,
        conf: float = 0.25,
        iou: float = 0.45,
    ):
        require_permission(deps, request, "detect")

        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_file:
                content = await file.read()
                tmp_file.write(content)
                tmp_path = tmp_file.name

            model = deps.get_model(model_path)
            params = deps.build_inference_params(deps.get_config(), conf=conf, iou=iou)
            results = model.model.predict(
                source=tmp_path,
                conf=params["conf"],
                iou=params["iou"],
                imgsz=params["imgsz"],
                device=params["device"],
                half=params["half"],
                save=True,
                verbose=False,
            )

            return success_response(
                message="视频检测完成",
                results_path=str(results[0].save_dir) if results else None,
            )
        except Exception as exc:
            log_and_raise_http_error(deps.logger, "视频检测失败", exc)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)
