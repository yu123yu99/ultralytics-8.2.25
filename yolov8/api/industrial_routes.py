#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Industrial audit and operations routes."""

import asyncio
import math
import mimetypes
import time
from pathlib import Path
from typing import Any

from yolov8.api.response_models import AlertHistoryResponse, StreamStatusResponse
from yolov8.api.route_utils import (
    build_error_responses,
    log_and_raise_http_error,
    require_permission,
    success_response,
)


_DEFAULT_ALERT_HISTORY_MAX_LIMIT = 2000


def _alert_history_max_limit(deps) -> int:
    try:
        config = deps.get_config()
        return max(1, int(config.get("api.alert_history_max_limit", default=_DEFAULT_ALERT_HISTORY_MAX_LIMIT)))
    except Exception:
        return _DEFAULT_ALERT_HISTORY_MAX_LIMIT


def _config_get(config: Any, key: str, default: Any = None) -> Any:
    try:
        return config.get(key, default=default)
    except TypeError:
        return config.get(key, default)


def _allowed_clip_extensions(config: Any) -> set[str]:
    values = _config_get(config, "api.allowed_clip_extensions")
    if not isinstance(values, list) or not values:
        raise ValueError(
            "api.allowed_clip_extensions must be a non-empty list"
        )
    extensions = set()
    for value in values:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                "api.allowed_clip_extensions must be a non-empty list"
            )
        extension = value.strip().lower()
        if not extension.startswith("."):
            extension = f".{extension}"
        if extension in {".", ".."} or "/" in extension or "\\" in extension:
            raise ValueError(f"invalid clip extension: {value}")
        extensions.add(extension)
    return extensions


def _managed_clip_path(config: Any, clip_path: str) -> Path:
    from fastapi import HTTPException

    if not isinstance(clip_path, str) or not clip_path.strip():
        raise HTTPException(
            status_code=404,
            detail="取证录像路径无效",
        )
    clip_root_value = _config_get(config, "nvr.clip_dir")
    if not isinstance(clip_root_value, str) or not clip_root_value.strip():
        raise ValueError("nvr.clip_dir must be configured")
    clip_root = Path(clip_root_value).expanduser().resolve()
    clip_file = Path(clip_path).expanduser().resolve()
    try:
        clip_file.relative_to(clip_root)
    except ValueError as exc:
        raise HTTPException(
            status_code=403,
            detail="取证录像路径不在允许的录像目录内",
        ) from exc
    if clip_file.suffix.lower() not in _allowed_clip_extensions(config):
        raise HTTPException(
            status_code=403,
            detail="取证录像文件类型不允许下载",
        )
    return clip_file


def register_industrial_routes(app, deps) -> None:
    from fastapi import HTTPException, Request

    @app.get(
        "/api/v1/alerts/history",
        response_model=AlertHistoryResponse,
        responses=build_error_responses(400, 403, 500),
        summary="报警历史查询",
        tags=["工业审计"],
    )
    async def get_alert_history(
        request: Request,
        start: float = None,
        end: float = None,
        rule_id: str = None,
        limit: int = 200,
    ):
        require_permission(deps, request, "read")
        now = time.time()
        start = (now - 86400) if start is None else start
        end = now if end is None else end
        try:
            if limit <= 0:
                raise HTTPException(status_code=400, detail="limit 必须大于 0")
            if not math.isfinite(start) or not math.isfinite(end):
                raise HTTPException(
                    status_code=400,
                    detail="start 和 end 必须是有限数值",
                )
            if start > end:
                raise HTTPException(status_code=400, detail="start 不能晚于 end")

            limit = min(limit, _alert_history_max_limit(deps))

            from yolov8.core.audit_logger import AuditLogger

            rows = await asyncio.to_thread(
                AuditLogger.instance().query_alerts,
                start,
                end,
                rule_id=rule_id,
                limit=limit,
            )
            return success_response(count=len(rows), alerts=rows)
        except HTTPException:
            raise
        except Exception as exc:
            log_and_raise_http_error(deps.logger, "[API] 报警历史查询失败", exc)

    @app.get(
        "/api/v1/alerts/{alert_id}/clip",
        responses=build_error_responses(400, 403, 404, 500),
        summary="下载取证录像",
        tags=["工业审计"],
    )
    async def download_alert_clip(request: Request, alert_id: int):
        from fastapi.responses import FileResponse

        require_permission(deps, request, "read")
        try:
            if alert_id <= 0:
                raise HTTPException(
                    status_code=400,
                    detail="alert_id 必须大于 0",
                )
            from yolov8.core.audit_logger import AuditLogger

            target = await asyncio.to_thread(
                AuditLogger.instance().query_alert_by_id,
                alert_id,
            )
            if not target:
                raise HTTPException(status_code=404, detail=f"报警 ID={alert_id} 不存在")

            clip_path = target.get("clip_path") or ""
            if not clip_path:
                raise HTTPException(
                    status_code=404,
                    detail="取证录像尚未生成",
                )
            clip_file = await asyncio.to_thread(
                _managed_clip_path,
                deps.get_config(),
                clip_path,
            )
            if not clip_path or not await asyncio.to_thread(clip_file.is_file):
                raise HTTPException(
                    status_code=404,
                    detail=f"取证录像未生成或文件不存在: {clip_path}",
                )

            return FileResponse(
                path=str(clip_file),
                media_type=(
                    mimetypes.guess_type(clip_file.name)[0]
                    or "application/octet-stream"
                ),
                filename=clip_file.name,
            )
        except HTTPException:
            raise
        except Exception as exc:
            log_and_raise_http_error(deps.logger, "下载取证录像失败", exc)

    @app.get(
        "/api/v1/streams/status",
        response_model=StreamStatusResponse,
        responses=build_error_responses(403, 500),
        summary="RTSP 流状态",
        tags=["工业运维"],
    )
    async def get_streams_status(request: Request):
        require_permission(deps, request, "read")
        try:
            from yolov8.core.rtsp_stream_manager import RTSPStreamManager

            manager = getattr(RTSPStreamManager, "_global_instance", None)
            if manager is None:
                return success_response(streams=[], note="RTSP 管理器未启动")
            streams = await asyncio.to_thread(manager.get_status)
            return success_response(streams=streams)
        except Exception as exc:
            log_and_raise_http_error(deps.logger, "获取 RTSP 流状态失败", exc)
