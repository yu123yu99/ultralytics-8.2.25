#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Model management routes for the local API server."""

import os
from pathlib import Path
from typing import Optional

from yolov8.api.response_models import MessageResponse, ModelsListResponse, ModelUploadResponse
from yolov8.api.route_utils import (
    build_error_responses,
    log_and_raise_http_error,
    require_permission,
    success_response,
)


def register_model_routes(app, deps) -> None:
    from fastapi import File, HTTPException, Request, UploadFile

    default_model_path = "yolov8/weights/yolov8n.pt"

    @app.get(
        "/api/v1/models",
        response_model=ModelsListResponse,
        responses=build_error_responses(500),
    )
    async def list_models():
        try:
            config = deps.get_config()
            model_paths = {
                "train": config.get("model.paths.train", default=default_model_path),
                "predict": config.get("model.paths.predict", default=default_model_path),
                "webcam": config.get("model.paths.webcam", default=default_model_path),
                "video": config.get("model.paths.video", default=default_model_path),
            }

            available_models = {}
            for key, path in model_paths.items():
                if Path(path).exists():
                    size_mb = Path(path).stat().st_size / (1024 * 1024)
                    available_models[key] = {
                        "path": path,
                        "size_mb": round(size_mb, 2),
                        "cached": deps.runtime.is_model_cached(path),
                    }

            return success_response(models=available_models)
        except Exception as exc:
            log_and_raise_http_error(deps.logger, "列出模型失败", exc)

    @app.get(
        "/api/v1/models/{model_path:path}/info",
        response_model=deps.model_info_response_model,
        responses=build_error_responses(404, 500),
    )
    async def get_model_info(model_path: str):
        try:
            config = deps.get_config()
            model = deps.get_model(model_path)
            model_file = Path(model_path)
            model_size_mb = model_file.stat().st_size / (1024 * 1024) if model_file.exists() else 0

            classes = []
            if hasattr(model, "model") and hasattr(model.model, "names"):
                classes = list(model.model.names.values())

            return deps.model_info_response_model(
                model_path=model_path,
                model_size_mb=round(model_size_mb, 2),
                classes=classes,
                input_size=tuple(config.get("model.input_size", [640, 640])),
                device=str(model.model.device)
                if hasattr(model, "model") and hasattr(model.model, "device")
                else "unknown",
            )
        except Exception as exc:
            log_and_raise_http_error(deps.logger, "获取模型信息失败", exc)

    @app.post(
        "/api/v1/models/upload",
        response_model=ModelUploadResponse,
        responses=build_error_responses(400, 403, 413, 422, 500),
    )
    async def upload_model(
        request: Request,
        file: UploadFile = File(...),
        model_name: Optional[str] = None,
    ):
        require_permission(deps, request, "admin")

        try:
            config = deps.get_config()
            if model_name is None:
                model_name = file.filename

            model_name = os.path.basename(model_name or "")
            if not model_name:
                raise ValueError("无效的文件名")

            save_dir = Path(config.get("paths.weights", "yolov8/weights"))
            save_dir.mkdir(parents=True, exist_ok=True)
            save_path = save_dir / model_name

            max_mb = float(config.get("api.max_upload_size_mb", 500))
            max_upload_size = int(max_mb * 1024 * 1024)
            size_read = 0
            with open(save_path, "wb") as handle:
                while chunk := await file.read(1024 * 1024):
                    size_read += len(chunk)
                    if size_read > max_upload_size:
                        save_path.unlink(missing_ok=True)
                        raise ValueError(f"上传文件超出最大允许限制 ({max_mb} MB)")
                    handle.write(chunk)

            return success_response(message="模型上传成功", model_path=str(save_path))
        except Exception as exc:
            log_and_raise_http_error(deps.logger, "上传模型失败", exc)

    @app.delete(
        "/api/v1/models/{model_path:path}",
        response_model=MessageResponse,
        responses=build_error_responses(403, 404, 500),
    )
    async def delete_model(request: Request, model_path: str):
        require_permission(deps, request, "admin")

        try:
            model_file = Path(model_path)
            if not model_file.exists():
                raise HTTPException(status_code=404, detail="模型文件不存在")

            deps.runtime.discard_cached_model(model_path)
            model_file.unlink()

            return success_response(message="模型已删除")
        except HTTPException:
            raise
        except Exception as exc:
            log_and_raise_http_error(deps.logger, "删除模型失败", exc)
