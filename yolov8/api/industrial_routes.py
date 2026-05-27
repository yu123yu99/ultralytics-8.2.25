#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Industrial audit and operations routes."""

import time

from yolov8.api.response_models import AlertHistoryResponse, StreamStatusResponse
from yolov8.api.route_utils import build_error_responses, log_and_raise_http_error, success_response


_DEFAULT_ALERT_HISTORY_MAX_LIMIT = 2000


def _alert_history_max_limit(deps) -> int:
    try:
        config = deps.get_config()
        return max(1, int(config.get("api.alert_history_max_limit", default=_DEFAULT_ALERT_HISTORY_MAX_LIMIT)))
    except Exception:
        return _DEFAULT_ALERT_HISTORY_MAX_LIMIT


def register_industrial_routes(app, deps) -> None:
    from fastapi import HTTPException

    @app.get(
        "/api/v1/alerts/history",
        response_model=AlertHistoryResponse,
        responses=build_error_responses(500),
        summary="报警历史查询",
        tags=["工业审计"],
    )
    async def get_alert_history(
        start: float = None,
        end: float = None,
        rule_id: str = None,
        limit: int = 200,
    ):
        now = time.time()
        start = start or (now - 86400)
        end = end or now
        try:
            if limit <= 0:
                raise HTTPException(status_code=400, detail="limit 必须大于 0")
            if start > end:
                raise HTTPException(status_code=400, detail="start 不能晚于 end")

            limit = min(limit, _alert_history_max_limit(deps))

            from yolov8.core.audit_logger import AuditLogger

            rows = AuditLogger.instance().query_alerts(start, end, rule_id=rule_id)
            return success_response(count=len(rows[:limit]), alerts=rows[:limit])
        except HTTPException:
            raise
        except Exception as exc:
            log_and_raise_http_error(deps.logger, "[API] 报警历史查询失败", exc)

    @app.get(
        "/api/v1/alerts/{alert_id}/clip",
        responses=build_error_responses(404, 500),
        summary="下载取证录像",
        tags=["工业审计"],
    )
    async def download_alert_clip(alert_id: int):
        from fastapi.responses import FileResponse

        try:
            import os
            from yolov8.core.audit_logger import AuditLogger

            rows = AuditLogger.instance().query_alerts(0, 9_999_999_999)
            target = next((row for row in rows if row.get("id") == alert_id), None)
            if not target:
                raise HTTPException(status_code=404, detail=f"报警 ID={alert_id} 不存在")

            clip_path = target.get("clip_path") or ""
            if not clip_path or not os.path.exists(clip_path):
                raise HTTPException(
                    status_code=404,
                    detail=f"取证录像未生成或文件不存在: {clip_path}",
                )

            return FileResponse(
                path=clip_path,
                media_type="video/mp4",
                filename=os.path.basename(clip_path),
            )
        except HTTPException:
            raise
        except Exception as exc:
            log_and_raise_http_error(deps.logger, "下载取证录像失败", exc)

    @app.get(
        "/api/v1/streams/status",
        response_model=StreamStatusResponse,
        responses=build_error_responses(500),
        summary="RTSP 流状态",
        tags=["工业运维"],
    )
    async def get_streams_status():
        try:
            from yolov8.core.rtsp_stream_manager import RTSPStreamManager

            manager = getattr(RTSPStreamManager, "_global_instance", None)
            if manager is None:
                return success_response(streams=[], note="RTSP 管理器未启动")
            return success_response(streams=manager.get_status())
        except Exception as exc:
            log_and_raise_http_error(deps.logger, "获取 RTSP 流状态失败", exc)
