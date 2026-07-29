#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared helpers for API route modules."""

from __future__ import annotations

from typing import Any

from yolov8.api.response_models import ApiErrorResponse


def success_response(**payload: Any) -> dict[str, Any]:
    return {"success": True, **payload}


def build_error_responses(*status_codes: int) -> dict[int, dict[str, Any]]:
    descriptions = {
        400: "Bad Request",
        401: "Unauthorized",
        403: "Forbidden",
        404: "Not Found",
        409: "Conflict",
        413: "Payload Too Large",
        422: "Validation Error",
        500: "Internal Server Error",
        503: "Service Unavailable",
    }
    return {
        code: {
            "model": ApiErrorResponse,
            "description": descriptions.get(code, "Error"),
        }
        for code in status_codes
    }


def require_permission(
    deps: Any,
    request: Any,
    permission: str,
    *,
    allow_missing_request: bool = False,
) -> None:
    from fastapi import HTTPException, status

    api_middleware = deps.get_api_middleware()
    if not api_middleware or not api_middleware.auth_enabled:
        return

    if request is None and allow_missing_request:
        return

    auth_info = getattr(request.state, "auth_info", None) if request is not None else None
    if not auth_info or not api_middleware.check_permission(auth_info, permission):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"权限不足，需要{permission}权限",
        )


def log_and_raise_http_error(
    logger: Any,
    action: str,
    exc: Exception,
    *,
    status_code: int = 500,
) -> None:
    from fastapi import HTTPException

    logger.error("%s: %s", action, exc)
    raise HTTPException(status_code=status_code, detail=str(exc))
