#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared runtime state for the local API server."""

from __future__ import annotations

import asyncio
import threading
from typing import Any, Callable, Dict, Optional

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
        self.model_lock = threading.Lock()
        self.current_model_path: Optional[str] = None
        self.detect_queue_count = 0
        self._queue_lock = threading.Lock()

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
            max_concurrent = self.config.get("api.max_concurrent_requests", default=4)
            self._detect_semaphore = asyncio.Semaphore(max_concurrent)
        return self._detect_semaphore

    def build_api_middleware(self, current_config: Any) -> Any:
        if not self.fastapi_available or self._create_api_middleware is None:
            return None

        auth_method_str = current_config.get("api.auth_method", default="api_key")
        auth_method = self._resolve_auth_method(auth_method_str)
        return self._create_api_middleware(
            auth_enabled=self._resolve_auth_enabled(current_config),
            rate_limit_enabled=current_config.get("api.rate_limit_enabled", default=True),
            auth_method=auth_method,
            max_requests=current_config.get("api.max_requests", default=100),
            time_window=current_config.get("api.time_window", default=60.0),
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

        if self.api_middleware is not None and getattr(self.api_middleware, "auth_enabled", False):
            self._ensure_default_api_key()

    def clear_model_cache(self) -> None:
        for engine in list(self.model_cache.values()):
            self._release_model(engine)
        self.model_cache.clear()
        self.current_model_path = None

    def discard_cached_model(self, model_path: str) -> bool:
        engine = self.model_cache.pop(model_path, None)
        if engine is None:
            return False

        self._release_model(engine)
        if self.current_model_path == model_path:
            self.current_model_path = None
        return True

    def is_model_cached(self, model_path: str) -> bool:
        return model_path in self.model_cache

    def cached_model_paths(self) -> list[str]:
        return list(self.model_cache.keys())

    def _resolve_auth_method(self, auth_method_str: str) -> Any:
        if self._auth_method_enum is None:
            return auth_method_str

        auth_method_map = {
            "api_key": self._auth_method_enum.API_KEY,
            "jwt": self._auth_method_enum.JWT,
            "session": self._auth_method_enum.SESSION,
            "none": self._auth_method_enum.NONE,
        }
        return auth_method_map.get(str(auth_method_str).lower(), self._auth_method_enum.API_KEY)

    def _ensure_default_api_key(self) -> None:
        authenticator = getattr(self.api_middleware, "authenticator", None)
        if authenticator is None:
            return

        try:
            default_key = authenticator.create_api_key(
                key_id="default",
                permissions=["*"],
                expires_in=None,
            )
            self.logger.info("默认API密钥已创建（仅显示一次）: %s", default_key)
        except Exception as exc:  # pragma: no cover - best effort logging
            self.logger.debug("默认API密钥创建失败: %s", exc)

    def _release_model(self, engine: Any) -> None:
        for method_name in ("close", "cleanup", "release"):
            method = getattr(engine, method_name, None)
            if callable(method):
                try:
                    method()
                except Exception as exc:  # pragma: no cover - best effort cleanup
                    self.logger.debug("释放模型资源失败: %s", exc)
                return
