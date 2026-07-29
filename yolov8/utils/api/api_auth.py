#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
API认证模块
支持JWT、API Key、Session等认证方式
"""

import hashlib
import hmac
import logging
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Dict, Optional

try:
    import jwt

    JWT_AVAILABLE = True
except ImportError:
    JWT_AVAILABLE = False


class AuthMethod(Enum):
    """认证方法"""

    API_KEY = "api_key"
    JWT = "jwt"
    SESSION = "session"
    NONE = "none"


@dataclass
class APIKey:
    """API密钥"""

    key_id: str
    key_hash: str
    permissions: list
    expires_at: Optional[float] = None
    created_at: float = None
    last_used_at: Optional[float] = None

    def __post_init__(self):
        if self.created_at is None:
            self.created_at = time.time()


class APIKeyExistsError(ValueError):
    """Raised when an API key identifier is already registered."""

    def __init__(self, key_id: str) -> None:
        super().__init__(f"API key identifier already exists: {key_id}")
        self.key_id = key_id


class APIAuthenticator:
    """
    API认证器
    支持多种认证方式
    """

    def __init__(
        self,
        secret_key: Optional[str] = None,
        auth_method: AuthMethod = AuthMethod.API_KEY,
        logger: Optional[logging.Logger] = None,
        jwt_expiration_sec: Optional[int] = None,
        session_expiration_sec: Optional[int] = None,
        config_manager: Optional[Any] = None,
    ):
        """
        初始化API认证器

        Args:
            secret_key: 密钥
            auth_method: 认证方法
            logger: 日志记录器
        """
        self.logger = logger or logging.getLogger(__name__)
        self.auth_method = auth_method
        self.secret_key = secret_key or self._generate_secret_key()
        self._lock = threading.RLock()

        # API密钥存储
        self.api_keys: Dict[str, APIKey] = {}

        # JWT配置
        self.jwt_algorithm = "HS256"
        if config_manager is None:
            from yolov8.utils.common.env_config import get_config_manager

            config_manager = get_config_manager()
        self.jwt_expiration = self._positive_duration(
            jwt_expiration_sec,
            config_manager.get("api.jwt_expiration_sec", default=None),
            "api.jwt_expiration_sec",
        )
        self.session_expiration = self._positive_duration(
            session_expiration_sec,
            config_manager.get("api.session_expiration_sec", default=None),
            "api.session_expiration_sec",
        )

        # Session存储
        self.sessions: Dict[str, Dict[str, Any]] = {}

        self._total_auth_attempts = 0
        self._successful_auths = 0
        self._failed_auths = 0

    @staticmethod
    def _positive_duration(explicit_value, configured_value, key: str) -> int:
        value = configured_value if explicit_value is None else explicit_value
        if isinstance(value, bool):
            raise ValueError(f"{key} must be a positive integer")
        try:
            duration = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key} must be a positive integer") from exc
        if duration <= 0:
            raise ValueError(f"{key} must be a positive integer")
        return duration

    def _generate_secret_key(self) -> str:
        """生成密钥"""
        import secrets

        return secrets.token_urlsafe(32)

    @staticmethod
    def _normalize_api_key_inputs(
        key_id: str,
        permissions: list,
        expires_in: Optional[int],
    ) -> tuple[str, list[str], Optional[float]]:
        if not isinstance(key_id, str) or not key_id.strip():
            raise ValueError("key_id must be a non-empty string")
        normalized_key_id = key_id.strip()
        if (
            not isinstance(permissions, list)
            or not permissions
            or any(
                not isinstance(permission, str) or not permission.strip()
                for permission in permissions
            )
        ):
            raise ValueError("permissions must be a non-empty string list")
        normalized_permissions = list(
            dict.fromkeys(permission.strip() for permission in permissions)
        )
        if expires_in is not None and (
            isinstance(expires_in, bool)
            or not isinstance(expires_in, int)
            or expires_in <= 0
        ):
            raise ValueError("expires_in must be a positive integer")
        expires_at = None if expires_in is None else time.time() + expires_in
        return normalized_key_id, normalized_permissions, expires_at

    def _store_api_key(
        self,
        key_id: str,
        key_hash: str,
        permissions: list[str],
        expires_at: Optional[float],
    ) -> None:
        with self._lock:
            if key_id in self.api_keys:
                raise APIKeyExistsError(key_id)
            self.api_keys[key_id] = APIKey(
                key_id=key_id,
                key_hash=key_hash,
                permissions=permissions,
                expires_at=expires_at,
            )
        self.logger.info("API密钥已创建: %s", key_id)

    def create_api_key(
        self, key_id: str, permissions: list, expires_in: Optional[int] = None
    ) -> str:
        """
        创建API密钥

        Args:
            key_id: 密钥ID
            permissions: 权限列表
            expires_in: 过期时间（秒）

        Returns:
            API密钥
        """
        import secrets

        key_id, permissions, expires_at = self._normalize_api_key_inputs(
            key_id,
            permissions,
            expires_in,
        )
        api_key = secrets.token_urlsafe(32)
        key_hash = hashlib.sha256(api_key.encode()).hexdigest()
        self._store_api_key(key_id, key_hash, permissions, expires_at)
        return api_key

    def register_api_key(
        self,
        key_id: str,
        api_key: str,
        permissions: list,
        expires_in: Optional[int] = None,
    ) -> None:
        """Register externally supplied API-key material without logging it."""
        if not isinstance(api_key, str) or not api_key or api_key != api_key.strip():
            raise ValueError(
                "api_key must be a non-empty string without surrounding whitespace"
            )
        key_id, permissions, expires_at = self._normalize_api_key_inputs(
            key_id,
            permissions,
            expires_in,
        )
        key_hash = hashlib.sha256(api_key.encode()).hexdigest()
        self._store_api_key(key_id, key_hash, permissions, expires_at)

    def verify_api_key(self, api_key: str) -> Optional[str]:
        """
        验证API密钥（增强审计版）

        Args:
            api_key: API密钥

        Returns:
            密钥ID（如果有效）或None
        """
        if not isinstance(api_key, str) or not api_key:
            with self._lock:
                self._total_auth_attempts += 1
                self._failed_auths += 1
            return None

        key_hash = hashlib.sha256(api_key.encode()).hexdigest()
        now = time.time()
        expired_key_id = None
        with self._lock:
            self._total_auth_attempts += 1
            for key_id, key_info in self.api_keys.items():
                if not hmac.compare_digest(key_info.key_hash, key_hash):
                    continue
                if key_info.expires_at is not None and now >= key_info.expires_at:
                    self._failed_auths += 1
                    expired_key_id = key_id
                    break

                self._successful_auths += 1
                key_info.last_used_at = now
                return key_id

            if expired_key_id is None:
                self._failed_auths += 1
        if expired_key_id is not None:
            self.logger.warning(
                "SECURITY ADVISORY: Attempted to use expired API Key: %s",
                expired_key_id,
            )
        return None

    def create_jwt_token(self, user_id: str, permissions: list) -> str:
        """
        创建JWT令牌

        Args:
            user_id: 用户ID
            permissions: 权限列表

        Returns:
            JWT令牌
        """
        if not JWT_AVAILABLE:
            raise ImportError("PyJWT未安装，无法使用JWT认证")

        payload = {
            "user_id": user_id,
            "permissions": permissions,
            "exp": datetime.now(timezone.utc) + timedelta(seconds=self.jwt_expiration),
            "iat": datetime.now(timezone.utc),
        }

        token = jwt.encode(payload, self.secret_key, algorithm=self.jwt_algorithm)
        return token

    def verify_jwt_token(self, token: str) -> Optional[Dict[str, Any]]:
        """
        验证JWT令牌

        Args:
            token: JWT令牌

        Returns:
            载荷（如果有效）或None
        """
        if not JWT_AVAILABLE:
            return None

        try:
            payload = jwt.decode(
                token, self.secret_key, algorithms=[self.jwt_algorithm]
            )
            with self._lock:
                self._total_auth_attempts += 1
                self._successful_auths += 1
            return payload
        except jwt.ExpiredSignatureError:
            with self._lock:
                self._total_auth_attempts += 1
                self._failed_auths += 1
            return None
        except jwt.InvalidTokenError:
            with self._lock:
                self._total_auth_attempts += 1
                self._failed_auths += 1
            return None

    def create_session(self, user_id: str, permissions: list) -> str:
        """
        创建会话

        Args:
            user_id: 用户ID
            permissions: 权限列表

        Returns:
            会话ID
        """
        import secrets

        session_id = secrets.token_urlsafe(32)

        now = time.time()
        with self._lock:
            self.sessions[session_id] = {
                "user_id": user_id,
                "permissions": list(permissions),
                "created_at": now,
                "expires_at": now + self.session_expiration,
            }

        return session_id

    def verify_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        """
        验证会话

        Args:
            session_id: 会话ID

        Returns:
            会话信息（如果有效）或None
        """
        with self._lock:
            self._total_auth_attempts += 1
            session = self.sessions.get(session_id)
            if session is not None and time.time() < session["expires_at"]:
                self._successful_auths += 1
                return {
                    **session,
                    "permissions": list(session["permissions"]),
                }
            if session is not None:
                del self.sessions[session_id]

            self._failed_auths += 1
        return None

    def authenticate(self, credentials: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        统一认证接口

        Args:
            credentials: 认证凭据

        Returns:
            认证结果（包含user_id和permissions）
        """
        if self.auth_method == AuthMethod.API_KEY:
            api_key = credentials.get("api_key")
            if api_key:
                key_id = self.verify_api_key(api_key)
                if key_id:
                    with self._lock:
                        key_info = self.api_keys.get(key_id)
                        if key_info is not None:
                            return {
                                "user_id": key_id,
                                "permissions": list(key_info.permissions),
                            }

        elif self.auth_method == AuthMethod.JWT:
            token = credentials.get("token")
            if token:
                payload = self.verify_jwt_token(token)
                if payload:
                    return {
                        "user_id": payload.get("user_id"),
                        "permissions": payload.get("permissions", []),
                    }

        elif self.auth_method == AuthMethod.SESSION:
            session_id = credentials.get("session_id")
            if session_id:
                session = self.verify_session(session_id)
                if session:
                    return {
                        "user_id": session.get("user_id"),
                        "permissions": session.get("permissions", []),
                    }

        return None

    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        with self._lock:
            return {
                "total_auth_attempts": self._total_auth_attempts,
                "successful_auths": self._successful_auths,
                "failed_auths": self._failed_auths,
                "auth_method": self.auth_method.value,
                "api_keys_count": len(self.api_keys),
                "sessions_count": len(self.sessions),
            }


def create_api_authenticator(
    secret_key: Optional[str] = None,
    auth_method: AuthMethod = AuthMethod.API_KEY,
    logger: Optional[logging.Logger] = None,
    **kwargs,
) -> APIAuthenticator:
    """创建API认证器实例"""
    return APIAuthenticator(
        secret_key=secret_key,
        auth_method=auth_method,
        logger=logger,
        **kwargs,
    )
