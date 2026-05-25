#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Global exception handlers for the local API server."""

from __future__ import annotations

from datetime import datetime
from typing import Any


def register_error_handlers(app: Any, deps: Any) -> None:
    from fastapi import HTTPException
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import JSONResponse

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request, exc: HTTPException):
        message, details = _extract_http_exception_detail(exc.detail)
        payload = _build_error_payload(
            code=_status_code_to_error_code(exc.status_code),
            message=message,
            path=getattr(request, "url", None).path if request is not None else None,
            details=details,
        )
        return JSONResponse(status_code=exc.status_code, content=payload)

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request, exc: RequestValidationError):
        payload = _build_error_payload(
            code="validation_error",
            message="请求参数校验失败",
            path=getattr(request, "url", None).path if request is not None else None,
            details=exc.errors(),
        )
        return JSONResponse(status_code=422, content=payload)

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request, exc: Exception):
        deps.logger.exception("未处理的 API 异常: %s", exc)
        payload = _build_error_payload(
            code="internal_server_error",
            message="内部服务器错误",
            path=getattr(request, "url", None).path if request is not None else None,
        )
        return JSONResponse(status_code=500, content=payload)


def _build_error_payload(
    *,
    code: str,
    message: str,
    path: str | None,
    details: Any = None,
) -> dict[str, Any]:
    error: dict[str, Any] = {"code": code, "message": message}
    if details not in (None, "", []):
        error["details"] = details

    payload: dict[str, Any] = {
        "success": False,
        "error": error,
        "timestamp": datetime.now().isoformat(),
    }
    if path:
        payload["path"] = path
    return payload


def _extract_http_exception_detail(detail: Any) -> tuple[str, Any]:
    if isinstance(detail, dict):
        message = str(detail.get("message") or detail.get("detail") or "请求处理失败")
        details = detail.get("details")
        return message, details

    if isinstance(detail, list):
        return "请求处理失败", detail

    if detail in (None, ""):
        return "请求处理失败", None

    return str(detail), None


def _status_code_to_error_code(status_code: int) -> str:
    mapping = {
        400: "bad_request",
        401: "unauthorized",
        403: "forbidden",
        404: "not_found",
        409: "conflict",
        413: "payload_too_large",
        422: "unprocessable_entity",
        429: "too_many_requests",
        500: "internal_server_error",
        503: "service_unavailable",
    }
    return mapping.get(status_code, f"http_{status_code}")
