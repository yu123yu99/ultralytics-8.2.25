"""Continuous inference traffic used while real backends are switched."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import threading
import time
from typing import Any, Callable

from yolov8.core.inference.backend_runtime_status import (
    build_backend_runtime_status,
)


@dataclass(frozen=True, slots=True)
class InferenceRequestRecord:
    """Outcome of one inference request accepted by the traffic worker."""

    phase: str
    requested_phase: str
    completed_phase: str
    round_index: int
    success: bool
    latency_ms: float
    detection_count: int
    image_width: int
    image_height: int
    backend: str
    device: str
    admission: str
    acceptance: str
    degraded: bool
    error: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class ContinuousInferenceTraffic:
    """Thread-safe producer of uninterrupted local inference requests."""

    def __init__(
        self,
        engine: Any,
        image: Path,
        *,
        worker_count: int,
        request_interval_sec: float,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._engine = engine
        self._image = image
        self._worker_count = int(worker_count)
        self._request_interval_sec = float(request_interval_sec)
        self._monotonic = monotonic
        self._condition = threading.Condition()
        self._phase = "idle"
        self._round_index = 0
        self._records: list[InferenceRequestRecord] = []
        self._stop_event = threading.Event()
        self._threads: list[threading.Thread] = []

    def set_phase(self, phase: str, *, round_index: int) -> None:
        with self._condition:
            self._phase = str(phase)
            self._round_index = int(round_index)
            self._condition.notify_all()

    def start(self) -> None:
        if self._threads:
            raise RuntimeError("continuous inference traffic has already started")
        for worker_index in range(self._worker_count):
            thread = threading.Thread(
                target=self._worker_loop,
                name=f"backend-soak-{worker_index + 1}",
                daemon=True,
            )
            self._threads.append(thread)
            thread.start()

    def wait_for_requests(
        self,
        phase: str,
        *,
        round_index: int,
        target_count: int,
        timeout_sec: float,
    ) -> bool:
        deadline = self._monotonic() + float(timeout_sec)
        with self._condition:
            while True:
                observed = sum(
                    1
                    for record in self._records
                    if record.phase == phase and record.round_index == round_index
                )
                if observed >= int(target_count):
                    return True
                remaining = deadline - self._monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(timeout=remaining)

    @property
    def records(self) -> tuple[InferenceRequestRecord, ...]:
        with self._condition:
            return tuple(self._records)

    def stop(self, *, join_timeout_sec: float) -> tuple[str, ...]:
        self._stop_event.set()
        with self._condition:
            self._condition.notify_all()
        deadline = self._monotonic() + float(join_timeout_sec)
        for thread in self._threads:
            remaining = max(deadline - self._monotonic(), 0.0)
            thread.join(timeout=remaining)
        return tuple(
            f"traffic worker did not stop: {thread.name}"
            for thread in self._threads
            if thread.is_alive()
        )

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._condition:
                requested_phase = self._phase
                requested_round = self._round_index
            started_at = self._monotonic()
            result = None
            error = ""
            try:
                result = self._engine.predict(
                    source=str(self._image),
                    save=False,
                    stream=False,
                    verbose=False,
                )
            except Exception as exc:  # each failure is part of the soak evidence
                error = f"{type(exc).__name__}: {exc}"
            latency_ms = round((self._monotonic() - started_at) * 1000.0, 3)

            try:
                status = build_backend_runtime_status(self._engine)
            except Exception as exc:  # pragma: no cover - defensive status capture
                status = {}
                suffix = f"status capture failed: {type(exc).__name__}: {exc}"
                error = f"{error}; {suffix}" if error else suffix

            with self._condition:
                completed_phase = self._phase
                completed_round = self._round_index
                crossed_phase = (
                    requested_phase != completed_phase
                    or requested_round != completed_round
                )
                phase = "transition" if crossed_phase else requested_phase
                round_index = (
                    max(requested_round, completed_round)
                    if crossed_phase
                    else requested_round
                )
                detections = getattr(result, "detections", ()) or ()
                self._records.append(
                    InferenceRequestRecord(
                        phase=phase,
                        requested_phase=requested_phase,
                        completed_phase=completed_phase,
                        round_index=round_index,
                        success=result is not None and not error,
                        latency_ms=latency_ms,
                        detection_count=len(detections),
                        image_width=int(getattr(result, "width", 0) or 0),
                        image_height=int(getattr(result, "height", 0) or 0),
                        backend=str(status.get("backend") or ""),
                        device=str(status.get("device") or ""),
                        admission=str(status.get("admission") or ""),
                        acceptance=str(status.get("acceptance") or ""),
                        degraded=bool(status.get("degraded")),
                        error=error,
                    )
                )
                self._condition.notify_all()

            if self._request_interval_sec > 0:
                self._stop_event.wait(self._request_interval_sec)
            else:
                time.sleep(0)


__all__ = ["ContinuousInferenceTraffic", "InferenceRequestRecord"]
