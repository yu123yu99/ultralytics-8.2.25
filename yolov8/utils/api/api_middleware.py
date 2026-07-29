#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
API中间件模块
提供认证、限流、日志等中间件功能
"""

import logging
import hashlib
from typing import Optional, Dict, Any, Callable
from functools import wraps
from starlette.requests import Request
from starlette.responses import JSONResponse

try:
    from fastapi import HTTPException, status

    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False

from yolov8.utils.common.standardized_logger import get_logger
from yolov8.utils.api.api_auth import AuthMethod, create_api_authenticator
from yolov8.utils.common.rate_limiter import create_rate_limiter


class APIMiddleware:
    """API中间件管理器"""

    def __init__(
        self,
        auth_enabled: bool = True,
        rate_limit_enabled: bool = True,
        auth_method: AuthMethod = AuthMethod.API_KEY,
        max_requests: int = 100,
        time_window: float = 60.0,
        rate_limit_max_clients: int = 10000,
        logger=None,
    ):
        """
        初始化API中间件

        Args:
            auth_enabled: 是否启用认证
            rate_limit_enabled: 是否启用限流
            auth_method: 认证方法
            max_requests: 时间窗口内最大请求数
            time_window: 时间窗口（秒）
            logger: 日志记录器
        """
        self.logger = logger or get_logger(__name__)
        self.auth_enabled = auth_enabled
        self.rate_limit_enabled = rate_limit_enabled

        # 初始化认证器
        if auth_enabled:
            self.authenticator = create_api_authenticator(
                auth_method=auth_method, logger=self.logger
            )
        else:
            self.authenticator = None

        # 初始化限流器
        if rate_limit_enabled:
            self.rate_limiter = create_rate_limiter(
                max_requests=max_requests,
                time_window=time_window,
                logger=self.logger,
                max_identifiers=rate_limit_max_clients,
            )
        else:
            self.rate_limiter = None

    def get_client_identifier(self, request: Request) -> str:
        """
        获取客户端标识符

        Args:
            request: FastAPI请求对象

        Returns:
            客户端标识符
        """
        # 优先使用API Key
        api_key = request.headers.get("X-API-Key")
        if api_key:
            digest = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]
            return f"api_key_{digest}"

        # 使用JWT token
        auth_header = request.headers.get("Authorization", "")
        if auth_header.startswith("Bearer "):
            token = auth_header[7:]
            digest = hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]
            return f"jwt_{digest}"

        # 使用Session ID
        session_id = request.headers.get("X-Session-ID")
        if session_id:
            digest = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:16]
            return f"session_{digest}"

        # 使用IP地址
        client_host = request.client.host if request.client else "unknown"
        return f"ip_{client_host}"

    def check_auth(self, request: Request) -> Optional[Dict[str, Any]]:
        """
        检查认证

        Args:
            request: FastAPI请求对象

        Returns:
            认证信息（如果成功）或None
        """
        if not self.auth_enabled or not self.authenticator:
            return {"user_id": "anonymous", "permissions": ["*"]}

        # 尝试从Header获取认证信息
        credentials = {}

        # API Key认证
        api_key = request.headers.get("X-API-Key")
        if api_key:
            credentials["api_key"] = api_key

        # JWT认证
        auth_header = request.headers.get("Authorization", "")
        if auth_header.startswith("Bearer "):
            token = auth_header[7:]
            credentials["token"] = token

        # Session认证
        session_id = request.headers.get("X-Session-ID")
        if session_id:
            credentials["session_id"] = session_id

        # 执行认证
        if credentials:
            return self.authenticator.authenticate(credentials)

        # 如果没有认证信息，检查是否允许匿名访问
        # 对于健康检查等公开端点，允许匿名访问
        # ✅ 性能优化：使用set替代list
        if request.url.path in {
            "/",
            "/health",
            "/healthz",
            "/docs",
            "/openapi.json",
            "/redoc",
        }:
            return {"user_id": "anonymous", "permissions": ["read"]}

        return None

    def check_rate_limit(self, identifier: str) -> bool:
        """
        检查速率限制

        Args:
            identifier: 客户端标识符

        Returns:
            是否允许请求
        """
        if not self.rate_limit_enabled or not self.rate_limiter:
            return True

        return self.rate_limiter.is_allowed(identifier)

    def check_permission(
        self, auth_info: Dict[str, Any], required_permission: str
    ) -> bool:
        """
        检查权限

        Args:
            auth_info: 认证信息
            required_permission: 所需权限

        Returns:
            是否有权限
        """
        if not auth_info:
            return False

        permissions = auth_info.get("permissions", [])

        # 超级管理员权限
        if "*" in permissions or "admin" in permissions:
            return True

        # 检查具体权限
        return required_permission in permissions

    async def auth_middleware(self, request: Request, call_next: Callable):
        """
        认证中间件

        Args:
            request: FastAPI请求对象
            call_next: 下一个中间件或路由处理函数

        Returns:
            响应对象
        """
        # 检查认证
        auth_info = self.check_auth(request)

        if auth_info is None:
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={
                    "error": "Unauthorized",
                    "message": "认证失败，请提供有效的API Key、JWT Token或Session ID",
                },
            )

        # 将认证信息添加到请求状态中
        request.state.auth_info = auth_info

        # 检查速率限制
        identifier = self.get_client_identifier(request)
        if not self.check_rate_limit(identifier):
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={
                    "error": "Too Many Requests",
                    "message": "请求过于频繁，请稍后再试",
                },
            )

        # 继续处理请求
        response = await call_next(request)

        # 添加认证统计到响应头
        if self.authenticator:
            stats = self.authenticator.get_statistics()
            response.headers["X-Auth-Attempts"] = str(
                stats.get("total_auth_attempts", 0)
            )

        return response

    def require_auth(self, required_permission: Optional[str] = None):
        """
        装饰器：要求认证

        Args:
            required_permission: 所需权限（None表示只需要认证）

        Returns:
            装饰器函数
        """

        def decorator(func: Callable):
            @wraps(func)
            async def wrapper(*args, **kwargs):
                # 从kwargs中获取request
                request = None
                for arg in args:
                    if isinstance(arg, Request):
                        request = arg
                        break

                if not request:
                    for value in kwargs.values():
                        if isinstance(value, Request):
                            request = value
                            break

                if not request:
                    raise HTTPException(
                        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                        detail="无法获取请求对象",
                    )

                # 检查认证
                auth_info = getattr(request.state, "auth_info", None)
                if not auth_info:
                    raise HTTPException(
                        status_code=status.HTTP_401_UNAUTHORIZED, detail="需要认证"
                    )

                # 检查权限
                if required_permission:
                    if not self.check_permission(auth_info, required_permission):
                        raise HTTPException(
                            status_code=status.HTTP_403_FORBIDDEN,
                            detail=f"权限不足，需要权限: {required_permission}",
                        )

                return await func(*args, **kwargs)

            return wrapper

        return decorator

    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        stats = {
            "auth_enabled": self.auth_enabled,
            "rate_limit_enabled": self.rate_limit_enabled,
        }

        if self.authenticator:
            stats["auth"] = self.authenticator.get_statistics()

        if self.rate_limiter:
            stats["rate_limit"] = self.rate_limiter.get_statistics()

        return stats


def create_api_middleware(
    auth_enabled: bool = True,
    rate_limit_enabled: bool = True,
    auth_method: AuthMethod = AuthMethod.API_KEY,
    max_requests: int = 100,
    time_window: float = 60.0,
    rate_limit_max_clients: int = 10000,
    logger: Optional[logging.Logger] = None,
) -> APIMiddleware:
    """
    创建API中间件实例

    Args:
        auth_enabled: 是否启用认证
        rate_limit_enabled: 是否启用限流
        auth_method: 认证方法
        max_requests: 时间窗口内最大请求数
        time_window: 时间窗口（秒）
        logger: 日志记录器

    Returns:
        APIMiddleware实例
    """
    return APIMiddleware(
        auth_enabled=auth_enabled,
        rate_limit_enabled=rate_limit_enabled,
        auth_method=auth_method,
        max_requests=max_requests,
        time_window=time_window,
        rate_limit_max_clients=rate_limit_max_clients,
        logger=logger,
    )
