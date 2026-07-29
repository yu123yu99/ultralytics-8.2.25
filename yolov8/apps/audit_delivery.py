from __future__ import annotations

import math
import sqlite3
import threading
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict


AUDIT_RECORD_KINDS = ("alert", "detection", "protocol", "ops")


def _positive_float(key: str, value: Any, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{key} must be a finite number")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be a finite number") from exc
    minimum_ok = parsed >= 0 if allow_zero else parsed > 0
    if not math.isfinite(parsed) or not minimum_ok:
        qualifier = "zero or greater" if allow_zero else "greater than zero"
        raise ValueError(f"{key} must be {qualifier}")
    return parsed


def _integer(key: str, value: Any, *, minimum: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{key} must be an integer >= {minimum}")
    try:
        parsed = int(value)
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{key} must be an integer >= {minimum}") from exc
    if not math.isfinite(numeric) or numeric != parsed or parsed < minimum:
        raise ValueError(f"{key} must be an integer >= {minimum}")
    return parsed


@dataclass(frozen=True)
class AuditRuntimeConfig:
    db_path: Path
    sqlite_timeout_sec: float
    queue_get_timeout_sec: float
    batch_size: int
    flush_interval_sec: float
    writer_join_timeout_sec: float
    queue_maxsize: int
    alert_enqueue_timeout_sec: float
    clip_error_max_chars: int
    write_retry_attempts: int
    write_retry_initial_delay_sec: float
    write_retry_backoff: float
    write_retry_max_delay_sec: float
    alert_query_limit: int
    detection_query_limit: int
    protocol_query_limit: int
    ops_query_limit: int

    @classmethod
    def from_getter(
        cls,
        getter: Callable[[str, Any], Any],
        db_path: str | None = None,
    ) -> "AuditRuntimeConfig":
        raw_path = db_path if db_path is not None else getter("audit.db_path", "data/audit.db")
        if not isinstance(raw_path, (str, Path)) or not str(raw_path).strip():
            raise ValueError("audit.db_path must be a non-empty filesystem path")

        retry_initial = _positive_float(
            "audit.write_retry_initial_delay_sec",
            getter("audit.write_retry_initial_delay_sec", 0.05),
            allow_zero=True,
        )
        retry_max = _positive_float(
            "audit.write_retry_max_delay_sec",
            getter("audit.write_retry_max_delay_sec", 1.0),
        )
        if retry_max < retry_initial:
            raise ValueError(
                "audit.write_retry_max_delay_sec must be >= "
                "audit.write_retry_initial_delay_sec"
            )

        return cls(
            db_path=Path(str(raw_path).strip()),
            sqlite_timeout_sec=_positive_float(
                "audit.sqlite_timeout_sec", getter("audit.sqlite_timeout_sec", 5.0)
            ),
            queue_get_timeout_sec=_positive_float(
                "audit.queue_get_timeout_sec",
                getter("audit.queue_get_timeout_sec", 0.5),
            ),
            batch_size=_integer(
                "audit.batch_size", getter("audit.batch_size", 50), minimum=1
            ),
            flush_interval_sec=_positive_float(
                "audit.flush_interval_sec", getter("audit.flush_interval_sec", 0.5)
            ),
            writer_join_timeout_sec=_positive_float(
                "audit.writer_join_timeout_sec",
                getter("audit.writer_join_timeout_sec", 5.0),
            ),
            queue_maxsize=_integer(
                "audit.queue_maxsize", getter("audit.queue_maxsize", 10000), minimum=1
            ),
            alert_enqueue_timeout_sec=_positive_float(
                "audit.alert_enqueue_timeout_sec",
                getter("audit.alert_enqueue_timeout_sec", 0.25),
                allow_zero=True,
            ),
            clip_error_max_chars=_integer(
                "audit.clip_error_max_chars",
                getter("audit.clip_error_max_chars", 1000),
                minimum=1,
            ),
            write_retry_attempts=_integer(
                "audit.write_retry_attempts",
                getter("audit.write_retry_attempts", 3),
                minimum=0,
            ),
            write_retry_initial_delay_sec=retry_initial,
            write_retry_backoff=_positive_float(
                "audit.write_retry_backoff",
                getter("audit.write_retry_backoff", 2.0),
            ),
            write_retry_max_delay_sec=retry_max,
            alert_query_limit=_integer(
                "audit.alert_query_limit",
                getter("audit.alert_query_limit", 1000),
                minimum=1,
            ),
            detection_query_limit=_integer(
                "audit.detection_query_limit",
                getter("audit.detection_query_limit", 5000),
                minimum=1,
            ),
            protocol_query_limit=_integer(
                "audit.protocol_query_limit",
                getter("audit.protocol_query_limit", 2000),
                minimum=1,
            ),
            ops_query_limit=_integer(
                "audit.ops_query_limit",
                getter("audit.ops_query_limit", 2000),
                minimum=1,
            ),
        )._validate_backoff()

    def _validate_backoff(self) -> "AuditRuntimeConfig":
        if self.write_retry_backoff < 1.0:
            raise ValueError("audit.write_retry_backoff must be >= 1.0")
        return self

    @property
    def signature(self) -> tuple[Any, ...]:
        return (
            str(self.db_path.resolve(strict=False)).casefold(),
            self.sqlite_timeout_sec,
            self.queue_get_timeout_sec,
            self.batch_size,
            self.flush_interval_sec,
            self.writer_join_timeout_sec,
            self.queue_maxsize,
            self.alert_enqueue_timeout_sec,
            self.clip_error_max_chars,
            self.write_retry_attempts,
            self.write_retry_initial_delay_sec,
            self.write_retry_backoff,
            self.write_retry_max_delay_sec,
            self.alert_query_limit,
            self.detection_query_limit,
            self.protocol_query_limit,
            self.ops_query_limit,
        )

    def retry_delay(self, retry_number: int) -> float:
        if self.write_retry_initial_delay_sec == 0:
            return 0.0
        return min(
            self.write_retry_max_delay_sec,
            self.write_retry_initial_delay_sec
            * (self.write_retry_backoff ** max(0, retry_number - 1)),
        )


def is_retryable_sqlite_error(error: BaseException) -> bool:
    if not isinstance(error, sqlite3.OperationalError):
        return False
    message = str(error).casefold()
    return "locked" in message or "busy" in message


class AuditDeliveryMetrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._accepted: Counter[str] = Counter()
        self._persisted: Counter[str] = Counter()
        self._failed: Counter[str] = Counter()
        self._dropped: Counter[str] = Counter()
        self._retry_attempts = 0
        self._writer_failures = 0
        self._last_error: str | None = None

    def accepted(self, kind: str) -> None:
        with self._lock:
            self._accepted[kind] += 1

    def persisted(self, kinds: list[str]) -> None:
        with self._lock:
            self._persisted.update(kinds)

    def failed(self, kinds: list[str], error: BaseException | str) -> None:
        with self._lock:
            self._failed.update(kinds)
            self._last_error = str(error)

    def dropped(self, kind: str) -> int:
        with self._lock:
            self._dropped[kind] += 1
            return self._dropped[kind]

    def retried(self, error: BaseException) -> int:
        with self._lock:
            self._retry_attempts += 1
            self._last_error = str(error)
            return self._retry_attempts

    def writer_failed(self, error: BaseException) -> None:
        with self._lock:
            self._writer_failures += 1
            self._last_error = str(error)

    def snapshot(
        self,
        *,
        queue_depth: int,
        running: bool,
        closed: bool,
        writer_error: str | None,
    ) -> Dict[str, Any]:
        with self._lock:
            accepted = {kind: self._accepted[kind] for kind in AUDIT_RECORD_KINDS}
            persisted = {kind: self._persisted[kind] for kind in AUDIT_RECORD_KINDS}
            failed = {kind: self._failed[kind] for kind in AUDIT_RECORD_KINDS}
            dropped = {kind: self._dropped[kind] for kind in AUDIT_RECORD_KINDS}
            return {
                "accepted_records": sum(accepted.values()),
                "persisted_records": sum(persisted.values()),
                "failed_records": sum(failed.values()),
                "dropped_records": sum(dropped.values()),
                "accepted_by_kind": accepted,
                "persisted_by_kind": persisted,
                "failed_by_kind": failed,
                "dropped_by_kind": dropped,
                "retry_attempts": self._retry_attempts,
                "writer_failures": self._writer_failures,
                "last_error": self._last_error,
                "writer_error": writer_error,
                "queue_depth": queue_depth,
                "running": running,
                "closed": closed,
            }


__all__ = [
    "AUDIT_RECORD_KINDS",
    "AuditDeliveryMetrics",
    "AuditRuntimeConfig",
    "is_retryable_sqlite_error",
]
