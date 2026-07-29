#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Model management routes for the local API server."""

import asyncio
import os
from pathlib import Path
from typing import Annotated, Optional

from yolov8.api.response_models import (
    MessageResponse,
    ModelsListResponse,
    ModelUploadResponse,
)
from yolov8.api.route_utils import (
    build_error_responses,
    log_and_raise_http_error,
    require_permission,
    success_response,
)
from yolov8.api.upload_persistence import (
    create_temporary_upload,
    publish_temporary_upload,
    remove_temporary_upload,
)
from yolov8.utils.common.filesystem_retry import (
    FilesystemRetrySettings,
    load_filesystem_retry_settings,
    retry_filesystem_access_error,
)
from yolov8.utils.inference_config import get_inference_model_path


_MODEL_ROOT_KEYS = ("paths.weights", "paths.models", "paths.checkpoints", "model.dir")


def _allowed_model_extensions(config) -> set[str]:
    values = config.get("api.allowed_model_extensions", default=None)
    if not isinstance(values, list) or not values:
        raise ValueError("api.allowed_model_extensions 必须是非空字符串列表")
    normalized = set()
    for value in values:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("api.allowed_model_extensions 必须是非空字符串列表")
        extension = value.strip().lower()
        if not extension.startswith("."):
            extension = f".{extension}"
        if extension in {".", ".."} or "/" in extension or "\\" in extension:
            raise ValueError(f"无效的模型文件扩展名: {value}")
        normalized.add(extension)
    return normalized


def _configured_model_roots(config) -> list[Path]:
    roots = []
    for key in _MODEL_ROOT_KEYS:
        value = config.get(key, default=None)
        if value:
            roots.append(Path(value).resolve())
    return roots


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _resolve_managed_model_path(config, model_path: str) -> Path:
    from fastapi import HTTPException

    resolved = Path(model_path).resolve()
    roots = _configured_model_roots(config)
    if not roots or not any(_is_relative_to(resolved, root) for root in roots):
        raise HTTPException(status_code=403, detail="模型路径不在允许的模型目录内")
    return resolved


def _validate_model_extension(config, model_path: Path) -> None:
    from fastapi import HTTPException

    allowed_extensions = _allowed_model_extensions(config)
    if allowed_extensions and model_path.suffix.lower() not in allowed_extensions:
        allowed = ", ".join(sorted(allowed_extensions))
        raise HTTPException(
            status_code=400, detail=f"不支持的模型文件扩展名，允许: {allowed}"
        )


def _positive_config_int(config, key: str) -> int:
    value = config.get(key, default=None)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{key} 必须是正整数")
    return value


def _model_file_size_mb(
    path: Path,
    retry_settings: FilesystemRetrySettings,
) -> Optional[float]:
    if not retry_filesystem_access_error(path.is_file, retry_settings):
        return None
    stat_result = retry_filesystem_access_error(path.stat, retry_settings)
    return stat_result.st_size / (1024 * 1024)


def register_model_routes(app, deps) -> None:
    from fastapi import File, HTTPException, Request, UploadFile

    @app.get(
        "/api/v1/models",
        response_model=ModelsListResponse,
        responses=build_error_responses(403, 500),
    )
    async def list_models(request: Request):
        require_permission(deps, request, "read")

        try:
            config = deps.get_config()
            retry_settings = load_filesystem_retry_settings(config)
            default_model_path = get_inference_model_path(config)
            model_paths = {
                "train": config.get("model.paths.train", default=default_model_path),
                "predict": config.get(
                    "model.paths.predict", default=default_model_path
                ),
                "webcam": config.get("model.paths.webcam", default=default_model_path),
                "video": config.get("model.paths.video", default=default_model_path),
            }

            available_models = {}
            for key, path in model_paths.items():
                size_mb = await asyncio.to_thread(
                    _model_file_size_mb,
                    Path(path),
                    retry_settings,
                )
                if size_mb is not None:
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
        responses=build_error_responses(403, 404, 500),
    )
    async def get_model_info(request: Request, model_path: str):
        require_permission(deps, request, "read")

        try:
            config = deps.get_config()
            retry_settings = load_filesystem_retry_settings(config)
            model_file = await asyncio.to_thread(
                _resolve_managed_model_path, config, model_path
            )
            _validate_model_extension(config, model_file)
            model_size_mb = await asyncio.to_thread(
                _model_file_size_mb,
                model_file,
                retry_settings,
            )
            if model_size_mb is None:
                raise HTTPException(status_code=404, detail="模型文件不存在")
            model = await asyncio.to_thread(deps.get_model, str(model_file))

            classes = []
            if hasattr(model, "model") and hasattr(model.model, "names"):
                classes = list(model.model.names.values())

            return deps.model_info_response_model(
                model_path=str(model_file),
                model_size_mb=round(model_size_mb, 2),
                classes=classes,
                input_size=tuple(config.get("model.input_size", [640, 640])),
                device=str(model.model.device)
                if hasattr(model, "model") and hasattr(model.model, "device")
                else "unknown",
            )
        except HTTPException:
            raise
        except Exception as exc:
            log_and_raise_http_error(deps.logger, "获取模型信息失败", exc)

    @app.post(
        "/api/v1/models/upload",
        response_model=ModelUploadResponse,
        responses=build_error_responses(400, 403, 413, 422, 500),
    )
    async def upload_model(
        request: Request,
        file: Annotated[UploadFile, File(...)],
        model_name: Optional[str] = None,
    ):
        require_permission(deps, request, "admin")

        try:
            config = deps.get_config()
            retry_settings = load_filesystem_retry_settings(config)
            if model_name is None:
                model_name = file.filename

            model_name = os.path.basename(model_name or "")
            if not model_name:
                raise HTTPException(status_code=400, detail="无效的文件名")

            save_dir = Path(config.get("paths.weights", "yolov8/weights"))
            await asyncio.to_thread(
                retry_filesystem_access_error,
                lambda: save_dir.mkdir(parents=True, exist_ok=True),
                retry_settings,
            )
            save_path = save_dir / model_name
            _validate_model_extension(config, save_path)

            max_upload_size = _positive_config_int(config, "api.max_model_upload_bytes")
            chunk_size = _positive_config_int(config, "api.model_upload_chunk_bytes")
            size_read = 0
            temp_path = await asyncio.to_thread(
                create_temporary_upload,
                prefix=f".{model_name}.",
                suffix=".upload",
                retry_settings=retry_settings,
                directory=save_dir,
            )
            handle = None
            try:
                handle = await asyncio.to_thread(temp_path.open, "wb")
                while chunk := await file.read(chunk_size):
                    size_read += len(chunk)
                    if size_read > max_upload_size:
                        max_mb = max_upload_size / (1024 * 1024)
                        raise HTTPException(
                            status_code=413,
                            detail=f"上传文件超出最大允许限制 ({max_mb:g} MB)",
                        )
                    await asyncio.to_thread(handle.write, chunk)
                if size_read == 0:
                    raise HTTPException(status_code=400, detail="上传模型不能为空")
                await asyncio.to_thread(handle.flush)
                await asyncio.to_thread(os.fsync, handle.fileno())
                await asyncio.to_thread(handle.close)
                handle = None
                await asyncio.to_thread(
                    publish_temporary_upload,
                    temp_path,
                    save_path,
                    retry_settings,
                )
            finally:
                if handle is not None:
                    try:
                        await asyncio.to_thread(handle.close)
                    except OSError:
                        deps.logger.warning(
                            "Failed to close model upload staging file %s",
                            temp_path,
                            exc_info=True,
                        )
                await asyncio.to_thread(
                    remove_temporary_upload,
                    temp_path,
                    retry_settings,
                    deps.logger,
                    label="model",
                )

            return success_response(message="模型上传成功", model_path=str(save_path))
        except HTTPException:
            raise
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
            config = deps.get_config()
            retry_settings = load_filesystem_retry_settings(config)
            model_file = await asyncio.to_thread(
                _resolve_managed_model_path, config, model_path
            )
            is_file = await asyncio.to_thread(
                retry_filesystem_access_error,
                model_file.is_file,
                retry_settings,
            )
            if not is_file:
                raise HTTPException(status_code=404, detail="模型文件不存在")

            _validate_model_extension(config, model_file)
            deps.runtime.discard_cached_model(str(model_file))
            await asyncio.to_thread(
                retry_filesystem_access_error,
                model_file.unlink,
                retry_settings,
            )

            return success_response(message="模型已删除")
        except HTTPException:
            raise
        except Exception as exc:
            log_and_raise_http_error(deps.logger, "删除模型失败", exc)
