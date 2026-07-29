from __future__ import annotations

import logging
from types import SimpleNamespace

from yolov8.utils.api.api_middleware import APIMiddleware
from yolov8.utils.common.rate_limiter import RateLimiter


def test_rate_limiter_keeps_independent_client_windows() -> None:
    now = [10.0]
    limiter = RateLimiter(
        max_requests=2,
        time_window=5.0,
        max_identifiers=4,
        clock=lambda: now[0],
    )

    assert limiter.is_allowed("client-a") is True
    assert limiter.is_allowed("client-a") is True
    assert limiter.is_allowed("client-a") is False
    assert limiter.is_allowed("client-b") is True
    assert limiter.is_allowed("client-b") is True

    now[0] += 5.0
    assert limiter.is_allowed("client-a") is True
    stats = limiter.get_statistics()
    assert stats["active_identifiers"] == 1
    assert stats["blocked_requests"] == 1


def test_rate_limiter_bounds_identifier_memory_without_evicting_active_window() -> None:
    now = [10.0]
    limiter = RateLimiter(
        max_requests=1,
        time_window=5.0,
        max_identifiers=2,
        clock=lambda: now[0],
        logger=logging.getLogger("test.api.rate-limiter"),
    )

    assert limiter.is_allowed("client-a") is True
    assert limiter.is_allowed("client-b") is True
    assert limiter.is_allowed("client-c") is False
    assert limiter.is_allowed("client-a") is False

    now[0] += 5.0
    assert limiter.is_allowed("client-c") is True
    assert limiter.get_statistics()["active_identifiers"] == 1


def test_client_identifier_hashes_the_full_credential() -> None:
    middleware = object.__new__(APIMiddleware)

    def request(api_key):
        return SimpleNamespace(
            headers={
                "X-API-Key": api_key,
                "Authorization": "",
            },
            client=SimpleNamespace(host="127.0.0.1"),
        )

    first = middleware.get_client_identifier(request("same-prefix-first"))
    second = middleware.get_client_identifier(request("same-prefix-second"))

    assert first != second
    assert "same-prefix" not in first
