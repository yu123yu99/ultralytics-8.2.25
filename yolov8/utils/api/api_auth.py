#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
API认证模块
支持JWT、API Key、Session等认证方式
"""

import time
import hashlib
import hmac
import logging
from typing import Dict, Optional, Any
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum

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

    def __post_init__(self):
        if self.created_at is None:
            self.created_at = time.time()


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

        # API密钥存储
        self.api_keys: Dict[str, APIKey] = {}

        # JWT配置
        self.jwt_algorithm = "HS256"
        self.jwt_expiration = 3600  # 1小时

        # Session存储
        self.sessions: Dict[str, Dict[str, Any]] = {}

        self._total_auth_attempts = 0
        self._successful_auths = 0
        self._failed_auths = 0

    def _generate_secret_key(self) -> str:
        """生成密钥"""
        import secrets

        return secrets.token_urlsafe(32)

    def create_api_key(self, key_id: str, permissions: list, expires_in: Optional[int] = None) -> str:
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

        api_key = secrets.token_urlsafe(32)
        key_hash = hashlib.sha256(api_key.encode()).hexdigest()

        expires_at = None
        if expires_in:
            expires_at = time.time() + expires_in

        self.api_keys[key_id] = APIKey(key_id=key_id, key_hash=key_hash, permissions=permissions, expires_at=expires_at)

        self.logger.info(f"API密钥已创建: {key_id}")
        return api_key

    def verify_api_key(self, api_key: str) -> Optional[str]:
        """
        验证API密钥（增强审计版）

        Args:
            api_key: API密钥

        Returns:
            密钥ID（如果有效）或None
        """
        self._total_auth_attempts += 1

        key_hash = hashlib.sha256(api_key.encode()).hexdigest()

        for key_id, key_info in self.api_keys.items():
            if key_info.key_hash == key_hash:
                # 检查是否过期
                if key_info.expires_at and time.time() > key_info.expires_at:
                    self._failed_auths += 1
                    self.logger.warning(f"SECURITY ADVISORY: Attempted to use expired API Key: {key_id}")
                    return None

                self._successful_auths += 1
                # 记录最后使用时间
                key_info.last_used_at = time.time()
                return key_id

        self._failed_auths += 1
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
            "exp": datetime.utcnow() + timedelta(seconds=self.jwt_expiration),
            "iat": datetime.utcnow(),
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

        self._total_auth_attempts += 1

        try:
            payload = jwt.decode(token, self.secret_key, algorithms=[self.jwt_algorithm])
            self._successful_auths += 1
            return payload
        except jwt.ExpiredSignatureError:
            self._failed_auths += 1
            return None
        except jwt.InvalidTokenError:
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

        self.sessions[session_id] = {
            "user_id": user_id,
            "permissions": permissions,
            "created_at": time.time(),
            "expires_at": time.time() + 3600,  # 1小时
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
        self._total_auth_attempts += 1

        if session_id in self.sessions:
            session = self.sessions[session_id]
            if time.time() < session["expires_at"]:
                self._successful_auths += 1
                return session
            else:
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
                    key_info = self.api_keys[key_id]
                    return {"user_id": key_id, "permissions": key_info.permissions}

        elif self.auth_method == AuthMethod.JWT:
            token = credentials.get("token")
            if token:
                payload = self.verify_jwt_token(token)
                if payload:
                    return {"user_id": payload.get("user_id"), "permissions": payload.get("permissions", [])}

        elif self.auth_method == AuthMethod.SESSION:
            session_id = credentials.get("session_id")
            if session_id:
                session = self.verify_session(session_id)
                if session:
                    return {"user_id": session.get("user_id"), "permissions": session.get("permissions", [])}

        return None

    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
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
) -> APIAuthenticator:
    """创建API认证器实例"""
    return APIAuthenticator(secret_key=secret_key, auth_method=auth_method, logger=logger)
