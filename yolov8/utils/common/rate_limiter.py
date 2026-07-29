#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Thread-safe per-client sliding-window rate limiting."""

from __future__ import annotations

import logging
import math
import time
from collections import OrderedDict, deque
from threading import Lock
from typing import Any, Callable, Dict, Optional


class RateLimiter:
    """Limit each client independently within a sliding time window."""

    _GLOBAL_IDENTIFIER = "__global__"

    def __init__(
        self,
        max_requests: int = 100,
        time_window: float = 60.0,
        logger: Optional[logging.Logger] = None,
        *,
        max_identifiers: int = 10000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if (
            isinstance(max_requests, bool)
            or not isinstance(max_requests, int)
            or max_requests <= 0
        ):
            raise ValueError("max_requests must be a positive integer")
        if isinstance(time_window, bool):
            raise ValueError("time_window must be a positive number")
        try:
            normalized_window = float(time_window)
        except (TypeError, ValueError) as exc:
            raise ValueError("time_window must be a positive number") from exc
        if not math.isfinite(normalized_window) or normalized_window <= 0:
            raise ValueError("time_window must be a positive number")
        if (
            isinstance(max_identifiers, bool)
            or not isinstance(max_identifiers, int)
            or max_identifiers <= 0
        ):
            raise ValueError("max_identifiers must be a positive integer")
        if not callable(clock):
            raise TypeError("clock must be callable")

        self.logger = logger or logging.getLogger(__name__)
        self.max_requests = max_requests
        self.time_window = normalized_window
        self.max_identifiers = max_identifiers
        self._clock = clock
        self._request_times: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = Lock()
        self._total_requests = 0
        self._allowed_requests = 0
        self._blocked_requests = 0

    def is_allowed(self, identifier: Optional[str] = None) -> bool:
        key = self._identifier_key(identifier)
        with self._lock:
            now = self._clock()
            self._total_requests += 1
            request_times = self._request_times.get(key)
            if request_times is None:
                self._prune_inactive(now)
                if len(self._request_times) >= self.max_identifiers:
                    self._blocked_requests += 1
                    return False
                request_times = deque()
                self._request_times[key] = request_times
            else:
                self._request_times.move_to_end(key)

            self._prune_queue(request_times, now)
            if len(request_times) >= self.max_requests:
                self._blocked_requests += 1
                return False

            request_times.append(now)
            self._allowed_requests += 1
            return True

    def wait_if_needed(self, identifier: Optional[str] = None) -> float:
        wait_time = 0.0
        key = self._identifier_key(identifier)
        while not self.is_allowed(identifier):
            with self._lock:
                request_times = self._request_times.get(key)
                if request_times:
                    wait_time = max(
                        0.0,
                        self.time_window - (self._clock() - request_times[0]),
                    )
            if wait_time > 0:
                time.sleep(wait_time)
        return wait_time

    def reset(self) -> None:
        with self._lock:
            self._request_times.clear()
        self.logger.info("Rate limiter reset")

    def get_statistics(self) -> Dict[str, Any]:
        with self._lock:
            now = self._clock()
            self._prune_inactive(now)
            current_requests = sum(
                len(request_times) for request_times in self._request_times.values()
            )
            active_identifiers = len(self._request_times)
            total_requests = self._total_requests
            allowed_requests = self._allowed_requests
            blocked_requests = self._blocked_requests

        return {
            "total_requests": total_requests,
            "allowed_requests": allowed_requests,
            "blocked_requests": blocked_requests,
            "current_requests_in_window": current_requests,
            "active_identifiers": active_identifiers,
            "max_identifiers": self.max_identifiers,
            "max_requests": self.max_requests,
            "time_window": self.time_window,
            "block_rate": (
                blocked_requests / total_requests if total_requests > 0 else 0.0
            ),
        }

    def reset_statistics(self) -> None:
        with self._lock:
            self._total_requests = 0
            self._allowed_requests = 0
            self._blocked_requests = 0
        self.logger.info("Rate limiter statistics reset")

    @classmethod
    def _identifier_key(cls, identifier: Optional[str]) -> str:
        if identifier is None:
            return cls._GLOBAL_IDENTIFIER
        return str(identifier)

    def _prune_inactive(self, now: float) -> None:
        expired_keys = []
        for key, request_times in self._request_times.items():
            self._prune_queue(request_times, now)
            if not request_times:
                expired_keys.append(key)
        for key in expired_keys:
            self._request_times.pop(key, None)

    def _prune_queue(self, request_times: deque[float], now: float) -> None:
        threshold = now - self.time_window
        while request_times and request_times[0] <= threshold:
            request_times.popleft()

    def __enter__(self) -> "RateLimiter":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        return False


def create_rate_limiter(
    max_requests: int = 100,
    time_window: float = 60.0,
    logger: Optional[logging.Logger] = None,
    *,
    max_identifiers: int = 10000,
) -> RateLimiter:
    return RateLimiter(
        max_requests,
        time_window,
        logger,
        max_identifiers=max_identifiers,
    )
