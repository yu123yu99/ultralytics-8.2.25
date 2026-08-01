"""Thread-safe signal collection for the production video failover runner."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import threading
import time
from typing import Any, Callable


@dataclass(frozen=True, slots=True)
class VideoFrameRecord:
    """One processed-frame observation emitted by ``VideoThread``."""

    frame_index: int
    source_frame_id: int
    stream_session_id: str
    source_timestamp: float
    emitted_timestamp: float
    observed_monotonic: float
    fps: float
    detection_count: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class VideoRuntimeTelemetry:
    """Collect Qt signal payloads without exposing mutable cross-thread state."""

    def __init__(
        self,
        *,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._monotonic = monotonic
        self._lock = threading.RLock()
        self._frames: list[VideoFrameRecord] = []
        self._backend_statuses: list[dict[str, Any]] = []
        self._runtime_states: list[str] = []
        self._errors: list[str] = []
        self._reload_successes: list[dict[str, Any]] = []
        self._reload_failures: list[str] = []

    def on_stats(self, payload: dict[str, Any]) -> None:
        record = VideoFrameRecord(
            frame_index=int(payload.get("frame_idx", 0) or 0),
            source_frame_id=int(payload.get("source_frame_id", 0) or 0),
            stream_session_id=str(payload.get("stream_session_id") or ""),
            source_timestamp=float(payload.get("source_timestamp", 0.0) or 0.0),
            emitted_timestamp=float(payload.get("timestamp", 0.0) or 0.0),
            observed_monotonic=self._monotonic(),
            fps=float(payload.get("fps", 0.0) or 0.0),
            detection_count=int(payload.get("count", 0) or 0),
        )
        with self._lock:
            self._frames.append(record)

    def on_backend_status(self, payload: dict[str, Any]) -> None:
        status = dict(payload)
        status["observed_monotonic"] = self._monotonic()
        with self._lock:
            self._backend_statuses.append(status)

    def on_runtime_state(self, state: str) -> None:
        with self._lock:
            self._runtime_states.append(str(state))

    def on_error(self, error: str) -> None:
        with self._lock:
            self._errors.append(str(error))

    def on_reload_succeeded(self, payload: dict[str, Any]) -> None:
        status = dict(payload)
        status["observed_monotonic"] = self._monotonic()
        with self._lock:
            self._reload_successes.append(status)

    def on_reload_failed(self, error: str) -> None:
        with self._lock:
            self._reload_failures.append(str(error))

    @property
    def frames(self) -> tuple[VideoFrameRecord, ...]:
        with self._lock:
            return tuple(self._frames)

    @property
    def frame_count(self) -> int:
        with self._lock:
            return len(self._frames)

    @property
    def backend_statuses(self) -> tuple[dict[str, Any], ...]:
        with self._lock:
            return tuple(dict(item) for item in self._backend_statuses)

    @property
    def latest_backend_status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._backend_statuses[-1]) if self._backend_statuses else {}

    @property
    def runtime_states(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._runtime_states)

    @property
    def errors(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._errors)

    @property
    def reload_successes(self) -> tuple[dict[str, Any], ...]:
        with self._lock:
            return tuple(dict(item) for item in self._reload_successes)

    @property
    def reload_failures(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._reload_failures)


__all__ = ["VideoFrameRecord", "VideoRuntimeTelemetry"]
