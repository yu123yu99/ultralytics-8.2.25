"""Validated HTTP request helpers used by health checks and downloads."""

from __future__ import annotations

import urllib.request
from collections.abc import Collection, Mapping
from typing import Any
from urllib.parse import urlsplit

DEFAULT_HTTP_SCHEMES = frozenset({"http", "https"})


def _request_url(value: str | urllib.request.Request) -> str:
    if isinstance(value, urllib.request.Request):
        return str(value.full_url)
    return str(value or "")


def validate_http_url(
    value: str | urllib.request.Request,
    *,
    allowed_schemes: Collection[str] = DEFAULT_HTTP_SCHEMES,
    allow_credentials: bool = False,
) -> str:
    """Validate an absolute HTTP URL and return its normalized source text."""
    raw = _request_url(value)
    if not raw or raw != raw.strip():
        raise ValueError("HTTP URL 不能为空或包含首尾空白")
    if any(ord(char) < 32 or ord(char) == 127 for char in raw):
        raise ValueError("HTTP URL 包含控制字符")

    normalized_schemes = {str(item).strip().lower() for item in allowed_schemes}
    try:
        parsed = urlsplit(raw)
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"HTTP URL 格式无效: {exc}") from exc
    scheme = parsed.scheme.lower()
    if scheme not in normalized_schemes:
        allowed = ", ".join(sorted(normalized_schemes))
        raise ValueError(f"HTTP URL 协议必须为: {allowed}")
    if not parsed.hostname:
        raise ValueError("HTTP URL 必须包含主机名")
    if port is not None and not 1 <= port <= 65535:
        raise ValueError("HTTP URL 端口必须位于 1-65535")
    has_credentials = parsed.username is not None or parsed.password is not None
    if not allow_credentials and has_credentials:
        raise ValueError("HTTP URL 不允许内嵌用户名或密码")
    return raw


def build_http_request(
    url: str,
    *,
    data: bytes | None = None,
    headers: Mapping[str, str] | None = None,
    method: str | None = None,
    allowed_schemes: Collection[str] = DEFAULT_HTTP_SCHEMES,
) -> urllib.request.Request:
    """Build a request only after validating its URL."""
    validated = validate_http_url(url, allowed_schemes=allowed_schemes)
    return urllib.request.Request(  # noqa: S310 - validated HTTP(S) URL
        validated,
        data=data,
        headers=dict(headers or {}),
        method=method,
    )


def open_http_url(
    value: str | urllib.request.Request,
    *,
    timeout: float | None = None,
    allowed_schemes: Collection[str] = DEFAULT_HTTP_SCHEMES,
) -> Any:
    """Open a validated HTTP(S) URL with the standard urllib opener."""
    validate_http_url(value, allowed_schemes=allowed_schemes)
    if timeout is None:
        return urllib.request.urlopen(value)  # noqa: S310 - validated above
    return urllib.request.urlopen(  # noqa: S310 - validated above
        value,
        timeout=timeout,
    )


__all__ = [
    "DEFAULT_HTTP_SCHEMES",
    "build_http_request",
    "open_http_url",
    "validate_http_url",
]
