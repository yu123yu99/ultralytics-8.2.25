#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared runtime state for the local API server."""

from __future__ import annotations

import asyncio
import hashlib
import os
import threading
from typing import Any, Callable, Dict, Optional

from yolov8.core.inference.backend_runtime_status import (
    build_backend_runtime_status,
)

_MISSING = object()


class ApiRuntime:
    """Holds mutable API runtime state outside the route module."""

    def __init__(
        self,
        *,
        config: Any,
        logger: Any,
        fastapi_available: bool,
        app: Any = None,
        create_api_middleware: Optional[Callable[..., Any]] = None,
        auth_method_enum: Any = None,
    ) -> None:
        self.config = config
        self.logger = logger
        self.fastapi_available = fastapi_available
        self.app = app
        self._create_api_middleware = create_api_middleware
        self._auth_method_enum = auth_method_enum
        self.api_middleware: Any = None
        self._detect_semaphore: Optional[asyncio.Semaphore] = None
        self.model_cache: Dict[str, Any] = {}
        self.model_lock = threading.RLock()
        self.current_model_path: Optional[str] = None
        self.detect_queue_count = 0
        self._queue_lock = threading.Lock()
        self._bootstrap_key_lock = threading.Lock()
        self._bootstrap_api_key: Optional[str] = None

    def try_increment_detect_queue(self, max_queue: int) -> bool:
        with self._queue_lock:
            if self.detect_queue_count >= max_queue:
                return False
            self.detect_queue_count += 1
            return True

    def decrement_detect_queue(self) -> int:
        with self._queue_lock:
            if self.detect_queue_count > 0:
                self.detect_queue_count -= 1
            return self.detect_queue_count

    def get_detect_queue_count(self) -> int:
        with self._queue_lock:
            return self.detect_queue_count

    def get_detect_semaphore(self) -> asyncio.Semaphore:
        if self._detect_semaphore is None:
            max_concurrent = self._positive_config_int("api.max_concurrent_requests")
            self._detect_semaphore = asyncio.Semaphore(max_concurrent)
        return self._detect_semaphore

    def build_api_middleware(self, current_config: Any) -> Any:
        if not self.fastapi_available or self._create_api_middleware is None:
            return None

        auth_method_str = current_config.get("api.auth_method", default="api_key")
        auth_method = self._resolve_auth_method(auth_method_str)
        return self._create_api_middleware(
            auth_enabled=self._resolve_auth_enabled(current_config),
            rate_limit_enabled=current_config.get(
                "api.rate_limit_enabled", default=True
            ),
            auth_method=auth_method,
            max_requests=current_config.get("api.max_requests", default=None),
            time_window=current_config.get("api.time_window", default=None),
            rate_limit_max_clients=current_config.get(
                "api.rate_limit_max_clients",
                default=None,
            ),
            logger=self.logger,
        )

    def _resolve_auth_enabled(self, current_config: Any) -> bool:
        try:
            value = current_config.get("api.auth_enabled", default=_MISSING)
        except TypeError:
            value = current_config.get("api.auth_enabled", _MISSING)

        if value is _MISSING:
            return True

        if isinstance(value, str):
            return value.strip().lower() not in {"0", "false", "no", "off", "none"}
        return bool(value)

    def refresh(self, cfg: Any = None, *, clear_model_cache: bool = False) -> None:
        if cfg is not None:
            self.config = cfg

        self._detect_semaphore = None
        with self._queue_lock:
            self.detect_queue_count = 0

        if clear_model_cache:
            self.clear_model_cache()

        self.api_middleware = self.build_api_middleware(self.config)
        if self.fastapi_available and self.app is not None:
            self.app.state.config = self.config
            self.app.state.api_middleware = self.api_middleware

        if self.api_middleware is not None and getattr(
            self.api_middleware, "auth_enabled", False
        ):
            self._ensure_default_api_key()

    def clear_model_cache(self) -> None:
        with self.model_lock:
            engines = list(
                {id(engine): engine for engine in self.model_cache.values()}.values()
            )
            self.model_cache.clear()
            self.current_model_path = None

        for engine in engines:
            self._release_model(engine)

    def discard_cached_model(self, model_path: str) -> bool:
        with self.model_lock:
            engine = self.model_cache.pop(model_path, None)
            if engine is not None and self.current_model_path == model_path:
                self.current_model_path = next(reversed(self.model_cache), None)
        if engine is None:
            return False

        self._release_model(engine)
        return True

    def is_model_cached(self, model_path: str) -> bool:
        with self.model_lock:
            return model_path in self.model_cache

    def cached_model_paths(self) -> list[str]:
        with self.model_lock:
            return list(self.model_cache.keys())

    def cached_backend_statuses(self) -> list[dict[str, Any]]:
        with self.model_lock:
            engines = list(
                {id(engine): engine for engine in self.model_cache.values()}.values()
            )
        statuses = [build_backend_runtime_status(engine) for engine in engines]
        return [
            status
            for status in statuses
            if status["backend"] or status["model_path"]
        ]

    def model_path_for_engine(self, engine: Any) -> Optional[str]:
        with self.model_lock:
            for model_path, cached_engine in self.model_cache.items():
                if cached_engine is engine:
                    return model_path
        return None

    def close(self) -> None:
        with self._bootstrap_key_lock:
            self._bootstrap_api_key = None
        self.clear_model_cache()

    def consume_bootstrap_api_key(self) -> Optional[str]:
        """Return an ephemeral bootstrap key once, then remove it from memory."""
        with self._bootstrap_key_lock:
            api_key = self._bootstrap_api_key
            self._bootstrap_api_key = None
            return api_key

    def release_model(self, engine: Any) -> None:
        self._release_model(engine)

    def _resolve_auth_method(self, auth_method_str: str) -> Any:
        if self._auth_method_enum is None:
            return auth_method_str

        auth_method_map = {
            "api_key": self._auth_method_enum.API_KEY,
            "jwt": self._auth_method_enum.JWT,
            "session": self._auth_method_enum.SESSION,
            "none": self._auth_method_enum.NONE,
        }
        return auth_method_map.get(
            str(auth_method_str).lower(), self._auth_method_enum.API_KEY
        )

    def _ensure_default_api_key(self) -> None:
        authenticator = getattr(self.api_middleware, "authenticator", None)
        if authenticator is None:
            return

        auth_method = getattr(authenticator, "auth_method", None)
        auth_method_value = getattr(auth_method, "value", auth_method)
        if auth_method_value not in (None, "api_key"):
            return

        key_id = self._required_nonempty_config_str("api.bootstrap_key_id")
        env_name = self._required_nonempty_config_str("api.bootstrap_key_env")
        permissions = self._required_nonempty_string_list(
            "api.bootstrap_key_permissions"
        )
        min_length = self._positive_config_int("api.bootstrap_key_min_length")
        allow_ephemeral = self._required_config_bool(
            "api.allow_ephemeral_bootstrap_key"
        )
        configured_key = os.getenv(env_name)
        if configured_key:
            if configured_key != configured_key.strip():
                raise ValueError(f"{env_name} must not contain surrounding whitespace")
            if len(configured_key) < min_length:
                raise ValueError(
                    f"{env_name} must contain at least {min_length} characters"
                )
            register_api_key = getattr(authenticator, "register_api_key", None)
            if not callable(register_api_key):
                raise TypeError("API authenticator cannot register supplied keys")
            register_api_key(
                key_id=key_id,
                api_key=configured_key,
                permissions=permissions,
                expires_in=None,
            )
            self.logger.info(
                "默认 API 密钥已从环境变量 %s 注册（指纹: %s）",
                env_name,
                self._key_fingerprint(configured_key),
            )
            return

        if not allow_ephemeral:
            raise RuntimeError(
                f"API authentication requires environment variable {env_name}"
            )
        bootstrap_key = authenticator.create_api_key(
            key_id=key_id,
            permissions=permissions,
            expires_in=None,
        )
        with self._bootstrap_key_lock:
            self._bootstrap_api_key = bootstrap_key
        self.logger.warning(
            "已生成内存临时 API 密钥（指纹: %s）；请由宿主读取一次，或设置环境变量 %s",
            self._key_fingerprint(bootstrap_key),
            env_name,
        )

    @staticmethod
    def _key_fingerprint(api_key: str) -> str:
        return hashlib.sha256(api_key.encode()).hexdigest()[:12]

    def _required_config_value(self, key: str) -> Any:
        try:
            value = self.config.get(key, default=_MISSING)
        except TypeError:
            value = self.config.get(key, _MISSING)
        if value is _MISSING:
            raise ValueError(f"Missing required API configuration: {key}")
        return value

    def _required_nonempty_config_str(self, key: str) -> str:
        value = self._required_config_value(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be a non-empty string")
        return value.strip()

    def _required_nonempty_string_list(self, key: str) -> list[str]:
        value = self._required_config_value(key)
        if (
            not isinstance(value, list)
            or not value
            or any(not isinstance(item, str) or not item.strip() for item in value)
        ):
            raise ValueError(f"{key} must be a non-empty string list")
        return list(dict.fromkeys(item.strip() for item in value))

    def _required_config_bool(self, key: str) -> bool:
        value = self._required_config_value(key)
        if not isinstance(value, bool):
            raise ValueError(f"{key} must be a boolean")
        return value

    def _positive_config_int(self, key: str) -> int:
        try:
            value = self.config.get(key, default=None)
        except TypeError:
            value = self.config.get(key, None)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{key} must be a positive integer")
        return value

    def _release_model(self, engine: Any) -> None:
        for method_name in ("close", "cleanup", "release"):
            method = getattr(engine, method_name, None)
            if callable(method):
                try:
                    method()
                except Exception as exc:  # pragma: no cover - best effort cleanup
                    self.logger.debug("释放模型资源失败: %s", exc)
                return
