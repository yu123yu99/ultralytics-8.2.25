#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Authentication and rate-limit routes for the local API server."""

import time

from yolov8.api.response_models import ApiKeyCreateResponse, AuthStatisticsResponse
from yolov8.api.route_utils import (
    build_error_responses,
    log_and_raise_http_error,
    require_permission,
    success_response,
)


def register_auth_routes(app, deps) -> None:
    from fastapi import HTTPException, Request

    @app.get(
        "/api/v1/auth/statistics",
        response_model=AuthStatisticsResponse,
        responses=build_error_responses(403, 500),
    )
    async def get_auth_statistics(request: Request):
        require_permission(deps, request, "admin")

        try:
            api_middleware = deps.get_api_middleware()
            if api_middleware:
                return success_response(statistics=api_middleware.get_statistics())

            return success_response(
                statistics={"auth_enabled": False, "rate_limit_enabled": False}
            )
        except Exception as exc:
            log_and_raise_http_error(deps.logger, "获取认证统计失败", exc)

    @app.post(
        "/api/v1/auth/create_key",
        response_model=ApiKeyCreateResponse,
        responses=build_error_responses(400, 403, 500),
    )
    async def create_api_key(request_data: dict, request: Request):
        require_permission(deps, request, "admin", allow_missing_request=True)

        try:
            api_middleware = deps.get_api_middleware()
            authenticator = getattr(api_middleware, "authenticator", None)
            if not api_middleware or not authenticator:
                raise HTTPException(status_code=400, detail="认证功能未启用")

            key_id = request_data.get("key_id", f"key_{int(time.time())}")
            permissions = request_data.get("permissions", ["detect"])
            expires_in = request_data.get("expires_in")

            api_key = authenticator.create_api_key(
                key_id=key_id,
                permissions=permissions,
                expires_in=expires_in,
            )

            return success_response(
                key_id=key_id,
                api_key=api_key,
                permissions=permissions,
                expires_in=expires_in,
                message="请妥善保管API密钥，此密钥仅显示一次",
            )
        except HTTPException:
            raise
        except Exception as exc:
            log_and_raise_http_error(deps.logger, "创建 API 密钥失败", exc)
