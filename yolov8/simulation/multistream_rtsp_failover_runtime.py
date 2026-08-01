"""Telemetry primitives for multi-stream RTSP/backend acceptance."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import Any, Callable, Mapping


@dataclass(frozen=True, slots=True)
class MultiStreamResultRecord:
    """One camera result returned by a production multi-camera batch."""

    camera_id: int
    source_frame_id: int
    stream_session_id: str
    observed_monotonic: float
    batch_elapsed_ms: float
    detection_count: int
    backend: str
    admission: str
    degraded: bool

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class MultiStreamRuntimeTelemetry:
    """Collect deterministic per-camera evidence from synchronous batch calls."""

    def __init__(
        self,
        *,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._monotonic = monotonic
        self._records: list[MultiStreamResultRecord] = []
        self._backend_statuses: list[dict[str, Any]] = []
        self._batch_latencies_ms: list[float] = []
        self._latest_status_signature: tuple[Any, ...] | None = None

    def record_batch(
        self,
        results: Mapping[int, Mapping[str, Any]],
        status: Mapping[str, Any],
        *,
        elapsed_ms: float,
    ) -> None:
        normalized_status = dict(status)
        normalized_status["observed_monotonic"] = self._monotonic()
        signature = _backend_status_signature(normalized_status)
        if signature != self._latest_status_signature:
            self._backend_statuses.append(normalized_status)
            self._latest_status_signature = signature
        self._batch_latencies_ms.append(round(float(elapsed_ms), 3))
        observed = self._monotonic()
        for camera_id, payload in results.items():
            self._records.append(
                MultiStreamResultRecord(
                    camera_id=int(camera_id),
                    source_frame_id=int(payload.get("frame_count", 0) or 0),
                    stream_session_id=str(
                        payload.get("stream_session_id") or ""
                    ),
                    observed_monotonic=observed,
                    batch_elapsed_ms=round(float(elapsed_ms), 3),
                    detection_count=int(payload.get("num_detections", 0) or 0),
                    backend=str(status.get("backend") or ""),
                    admission=str(status.get("admission") or ""),
                    degraded=bool(status.get("degraded")),
                )
            )

    @property
    def records(self) -> tuple[MultiStreamResultRecord, ...]:
        return tuple(self._records)

    @property
    def backend_statuses(self) -> tuple[dict[str, Any], ...]:
        return tuple(dict(item) for item in self._backend_statuses)

    @property
    def batch_latencies_ms(self) -> tuple[float, ...]:
        return tuple(self._batch_latencies_ms)

    @property
    def latest_backend_status(self) -> dict[str, Any]:
        return dict(self._backend_statuses[-1]) if self._backend_statuses else {}

    def offsets(self, camera_ids: tuple[int, ...]) -> dict[int, int]:
        counts = self.counts(camera_ids)
        return {camera_id: counts[camera_id] for camera_id in camera_ids}

    def counts(self, camera_ids: tuple[int, ...]) -> dict[int, int]:
        result = {camera_id: 0 for camera_id in camera_ids}
        for record in self._records:
            if record.camera_id in result:
                result[record.camera_id] += 1
        return result

    def counts_since(
        self,
        offsets: Mapping[int, int],
    ) -> dict[int, int]:
        current = self.counts(tuple(offsets))
        return {
            camera_id: current[camera_id] - int(offset)
            for camera_id, offset in offsets.items()
        }

    def records_for(self, camera_id: int) -> tuple[MultiStreamResultRecord, ...]:
        return tuple(
            record for record in self._records if record.camera_id == camera_id
        )

    def latest_session(self, camera_id: int) -> str:
        records = self.records_for(camera_id)
        return records[-1].stream_session_id if records else ""


def summarize_multistream_continuity(
    records: tuple[MultiStreamResultRecord, ...],
    camera_ids: tuple[int, ...],
) -> dict[str, Any]:
    """Summarize source-frame ordering independently inside each RTSP session."""

    cameras: dict[str, Any] = {}
    total_regressions = 0
    maximum_gap_ms = 0.0
    for camera_id in camera_ids:
        rows = [record for record in records if record.camera_id == camera_id]
        sessions: list[str] = []
        regressions = 0
        camera_gap_ms = 0.0
        previous: MultiStreamResultRecord | None = None
        for record in rows:
            if record.stream_session_id not in sessions:
                sessions.append(record.stream_session_id)
            if previous is not None:
                camera_gap_ms = max(
                    camera_gap_ms,
                    (record.observed_monotonic - previous.observed_monotonic)
                    * 1000.0,
                )
                if (
                    record.stream_session_id == previous.stream_session_id
                    and record.source_frame_id <= previous.source_frame_id
                ):
                    regressions += 1
            previous = record
        total_regressions += regressions
        maximum_gap_ms = max(maximum_gap_ms, camera_gap_ms)
        cameras[str(camera_id)] = {
            "result_count": len(rows),
            "session_count": len(sessions),
            "session_ids": sessions,
            "source_frame_regressions": regressions,
            "maximum_result_gap_ms": round(camera_gap_ms, 3),
        }
    return {
        "result_count": len(records),
        "source_frame_regressions": total_regressions,
        "maximum_result_gap_ms": round(maximum_gap_ms, 3),
        "cameras": cameras,
    }


def _backend_status_signature(status: Mapping[str, Any]) -> tuple[Any, ...]:
    recovery = status.get("recovery", {})
    observability = status.get("observability", {})
    return (
        status.get("backend"),
        status.get("device"),
        status.get("model_path"),
        status.get("admission"),
        status.get("acceptance"),
        status.get("degraded"),
        recovery.get("state") if isinstance(recovery, Mapping) else None,
        recovery.get("attempt_count") if isinstance(recovery, Mapping) else None,
        (
            observability.get("state")
            if isinstance(observability, Mapping)
            else None
        ),
    )


__all__ = [
    "MultiStreamResultRecord",
    "MultiStreamRuntimeTelemetry",
    "summarize_multistream_continuity",
]
