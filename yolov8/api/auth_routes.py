#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Authentication and rate-limit routes for the local API server."""

import re
import uuid
from typing import Any

from yolov8.api.response_models import ApiKeyCreateResponse, AuthStatisticsResponse
from yolov8.api.route_utils import (
    build_error_responses,
    log_and_raise_http_error,
    require_permission,
    success_response,
)
from yolov8.utils.api.api_auth import APIKeyExistsError

_API_KEY_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.:-]+$")


def _config_get(config: Any, key: str, default: Any = None) -> Any:
    try:
        return config.get(key, default=default)
    except TypeError:
        return config.get(key, default)


def _positive_config_int(config: Any, key: str) -> int:
    value = _config_get(config, key)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{key} must be a positive integer")
    return value


def _validate_key_request(request_data: Any, config: Any) -> dict[str, Any]:
    from fastapi import HTTPException

    if not isinstance(request_data, dict):
        raise HTTPException(
            status_code=400,
            detail="request body must be a JSON object",
        )
    key_id = request_data.get("key_id")
    if key_id is None:
        key_id = f"key_{uuid.uuid4().hex}"
    if not isinstance(key_id, str) or not key_id.strip():
        raise HTTPException(
            status_code=400,
            detail="key_id must be a non-empty string",
        )
    key_id = key_id.strip()
    if len(key_id) > _positive_config_int(
        config,
        "api.max_api_key_id_length",
    ) or not _API_KEY_ID_PATTERN.fullmatch(key_id):
        raise HTTPException(
            status_code=400,
            detail="key_id has an invalid format or exceeds the configured limit",
        )

    permissions = request_data.get("permissions", ["detect"])
    max_permissions = _positive_config_int(
        config,
        "api.max_api_key_permissions",
    )
    if (
        not isinstance(permissions, list)
        or not permissions
        or len(permissions) > max_permissions
        or any(
            not isinstance(permission, str) or not permission.strip()
            for permission in permissions
        )
    ):
        raise HTTPException(
            status_code=400,
            detail="permissions must be a non-empty string list within the configured limit",
        )
    permissions = list(dict.fromkeys(permission.strip() for permission in permissions))
    allowed_permissions = _config_get(
        config,
        "api.allowed_api_key_permissions",
    )
    if not isinstance(allowed_permissions, list) or not allowed_permissions:
        raise ValueError("api.allowed_api_key_permissions must be a non-empty list")
    allowed = {
        permission.strip()
        for permission in allowed_permissions
        if isinstance(permission, str) and permission.strip()
    }
    if len(allowed) != len(allowed_permissions) or any(
        permission not in allowed for permission in permissions
    ):
        raise HTTPException(
            status_code=400,
            detail="permissions contain unsupported values",
        )

    expires_in = request_data.get("expires_in")
    if expires_in is not None:
        if (
            isinstance(expires_in, bool)
            or not isinstance(expires_in, int)
            or expires_in <= 0
            or expires_in
            > _positive_config_int(
                config,
                "api.max_api_key_expiration_sec",
            )
        ):
            raise HTTPException(
                status_code=400,
                detail="expires_in must be a positive integer within the configured limit",
            )
    return {
        "key_id": key_id,
        "permissions": permissions,
        "expires_in": expires_in,
    }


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
        responses=build_error_responses(400, 403, 409, 500),
    )
    async def create_api_key(request_data: dict, request: Request):
        require_permission(deps, request, "admin", allow_missing_request=True)

        try:
            api_middleware = deps.get_api_middleware()
            authenticator = getattr(api_middleware, "authenticator", None)
            if not api_middleware or not authenticator:
                raise HTTPException(status_code=400, detail="认证功能未启用")

            payload = _validate_key_request(
                request_data,
                deps.get_config(),
            )
            key_id = payload["key_id"]
            permissions = payload["permissions"]
            expires_in = payload["expires_in"]
            try:
                api_key = authenticator.create_api_key(
                    key_id=key_id,
                    permissions=permissions,
                    expires_in=expires_in,
                )
            except APIKeyExistsError as exc:
                raise HTTPException(
                    status_code=409,
                    detail="key_id already exists",
                ) from exc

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
