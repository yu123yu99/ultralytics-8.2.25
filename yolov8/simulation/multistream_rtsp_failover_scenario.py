"""Scenario progression helpers for multi-stream RTSP failover acceptance."""

from __future__ import annotations

from typing import Any, Callable

from yolov8.simulation.backend_failover_soak_resources import SoakResourceSnapshot
from yolov8.simulation.multistream_rtsp_failover_config import (
    MultiStreamRTSPFailoverSettings,
)
from yolov8.simulation.multistream_rtsp_failover_report import (
    MultiStreamOutageEvidence,
    MultiStreamPhaseEvidence,
)
from yolov8.simulation.multistream_rtsp_failover_runtime import (
    MultiStreamRuntimeTelemetry,
)


class MultiStreamRTSPFailoverError(RuntimeError):
    """Raised when multi-stream isolation cannot complete safely."""


class MultiStreamRTSPScenarioRuntime:
    """Reusable phase, outage, telemetry, and cleanup primitives."""

    def _wait_for_stream_stability(
        self,
        detector: Any,
        manager: Any,
        telemetry: MultiStreamRuntimeTelemetry,
        *,
        settings: MultiStreamRTSPFailoverSettings,
        camera_ids: tuple[int, ...],
    ) -> dict[str, Any]:
        """Require a quiet healthy window before injecting either fault."""

        started_at = self._monotonic()
        deadline = started_at + settings.stability_timeout_sec
        stable_since: float | None = None
        stable_sessions: dict[int, str] = {}
        stable_reconnects: dict[int, int] = {}
        latest_status: dict[int, dict[str, Any]] = {}
        while self._monotonic() < deadline:
            backend_status = self._pump(detector, telemetry)
            if not self._is_production(backend_status):
                raise MultiStreamRTSPFailoverError(
                    "backend left production state during stream stability warmup: "
                    f"{backend_status}"
                )
            latest_status = self._status_by_camera(manager)
            sessions = {
                camera_id: telemetry.latest_session(camera_id)
                for camera_id in camera_ids
            }
            reconnects = {
                camera_id: int(
                    latest_status.get(camera_id, {}).get("reconnect_count", 0)
                    or 0
                )
                for camera_id in camera_ids
            }
            healthy = bool(
                set(latest_status) == set(camera_ids)
                and all(sessions.values())
                and all(
                    latest_status[camera_id].get("is_running")
                    and not latest_status[camera_id].get("is_reconnecting")
                    and latest_status[camera_id].get("last_frame_age_sec")
                    is not None
                    and float(latest_status[camera_id]["last_frame_age_sec"])
                    <= settings.maximum_stable_frame_age_sec
                    for camera_id in camera_ids
                )
            )
            now = self._monotonic()
            if not healthy:
                stable_since = None
                stable_sessions = {}
                stable_reconnects = {}
            elif (
                stable_since is None
                or sessions != stable_sessions
                or reconnects != stable_reconnects
            ):
                stable_since = now
                stable_sessions = sessions
                stable_reconnects = reconnects
            elif now - stable_since >= settings.stability_window_sec:
                return {
                    "stable": True,
                    "stable_duration_sec": round(now - stable_since, 3),
                    "elapsed_sec": round(now - started_at, 3),
                    "session_ids": {
                        str(camera_id): stable_sessions[camera_id]
                        for camera_id in camera_ids
                    },
                    "reconnect_counts": {
                        str(camera_id): stable_reconnects[camera_id]
                        for camera_id in camera_ids
                    },
                }
            self._sleep(settings.poll_interval_sec)
        raise MultiStreamRTSPFailoverError(
            "streams did not establish a stable baseline within "
            f"{settings.stability_timeout_sec}s; status={latest_status}"
        )

    def _run_outage_cycle(
        self,
        *,
        cycle_index: int,
        detector: Any,
        manager: Any,
        fixture: Any,
        telemetry: MultiStreamRuntimeTelemetry,
        settings: MultiStreamRTSPFailoverSettings,
        camera_ids: tuple[int, ...],
        unaffected_ids: tuple[int, ...],
        emergency_backend: str,
        fixture_pids: set[int],
        capture_worker_pids: set[int],
    ) -> MultiStreamOutageEvidence:
        target = settings.target_stream_index
        status_before = self._status_by_camera(manager)
        if set(status_before) != set(camera_ids):
            raise MultiStreamRTSPFailoverError(
                f"cycle {cycle_index} manager status is incomplete: {status_before}"
            )
        target_before = status_before[target]
        target_reconnect_before = int(
            target_before.get("reconnect_count", 0) or 0
        )
        target_session_before = telemetry.latest_session(target)
        unaffected_reconnect_before = {
            camera_id: int(status_before[camera_id].get("reconnect_count", 0) or 0)
            for camera_id in unaffected_ids
        }
        unaffected_sessions_before = {
            camera_id: telemetry.latest_session(camera_id)
            for camera_id in unaffected_ids
        }
        offsets = telemetry.offsets(camera_ids)
        batch_offset = len(telemetry.batch_latencies_ms)
        record_offsets = {
            camera_id: len(telemetry.records_for(camera_id))
            for camera_id in camera_ids
        }
        publisher_pid_before = self._publisher_pid(fixture, target)
        if publisher_pid_before:
            fixture_pids.add(publisher_pid_before)

        outage_started = self._monotonic()
        fixture.stop_publisher(target)
        disconnect_seen_at: float | None = None
        emergency_maintained = True
        deadline = (
            outage_started
            + settings.rtsp.outage_duration_sec
            + settings.phase_timeout_sec
        )
        while self._monotonic() < deadline:
            status = self._pump(detector, telemetry)
            emergency_maintained = emergency_maintained and self._is_emergency(
                status,
                emergency_backend,
            )
            manager_status = self._status_by_camera(manager)
            target_status = manager_status.get(target, {})
            if target_status.get("is_reconnecting") and disconnect_seen_at is None:
                disconnect_seen_at = self._monotonic()
            counts = telemetry.counts_since(offsets)
            unaffected_ready = all(
                counts[camera_id]
                >= settings.minimum_unaffected_results_during_outage
                for camera_id in unaffected_ids
            )
            if (
                disconnect_seen_at is not None
                and self._monotonic() - outage_started
                >= settings.rtsp.outage_duration_sec
                and unaffected_ready
            ):
                break
            self._sleep(settings.poll_interval_sec)
        else:
            raise MultiStreamRTSPFailoverError(
                f"cycle {cycle_index} outage evidence timed out; "
                f"counts={telemetry.counts_since(offsets)}, "
                f"status={self._status_by_camera(manager)}"
            )

        outage_ended = self._monotonic()
        if disconnect_seen_at is None:
            raise MultiStreamRTSPFailoverError(
                f"cycle {cycle_index} target reconnect state was not observed"
            )
        counts_during_outage = telemetry.counts_since(offsets)
        unaffected_gaps = {
            camera_id: self._maximum_window_gap_ms(
                telemetry.records_for(camera_id),
                start_index=record_offsets[camera_id],
                window_start=outage_started,
                window_end=outage_ended,
            )
            for camera_id in unaffected_ids
        }

        reconnect_started = self._monotonic()
        publisher_pid_after = int(fixture.start_publisher(target))
        fixture_pids.add(publisher_pid_after)
        reconnect_offsets = telemetry.offsets(camera_ids)
        deadline = reconnect_started + settings.phase_timeout_sec
        target_session_after = ""
        status_after: dict[int, dict[str, Any]] = {}
        while self._monotonic() < deadline:
            status = self._pump(detector, telemetry)
            emergency_maintained = emergency_maintained and self._is_emergency(
                status,
                emergency_backend,
            )
            status_after = self._status_by_camera(manager)
            target_status = status_after.get(target, {})
            target_session_after = telemetry.latest_session(target)
            counts = telemetry.counts_since(reconnect_offsets)
            all_streams_ready = all(
                counts[camera_id] >= settings.post_reconnect_results_per_stream
                for camera_id in camera_ids
            )
            target_reconnected = bool(
                target_status.get("is_running")
                and not target_status.get("is_reconnecting")
                and int(target_status.get("reconnect_count", 0) or 0)
                > target_reconnect_before
                and target_session_after
                and target_session_after != target_session_before
            )
            if target_reconnected and all_streams_ready:
                break
            self._sleep(settings.poll_interval_sec)
        else:
            raise MultiStreamRTSPFailoverError(
                f"cycle {cycle_index} target reconnect timed out; "
                f"counts={telemetry.counts_since(reconnect_offsets)}, "
                f"target_session={target_session_after}, status={status_after}"
            )

        capture_worker_pids.update(self._capture_worker_pids(manager))
        self._record_fixture_pids(fixture, fixture_pids)
        target_reconnect_after = int(
            status_after[target].get("reconnect_count", 0) or 0
        )
        unaffected_reconnect_deltas = {
            str(camera_id): int(
                status_after[camera_id].get("reconnect_count", 0) or 0
            )
            - unaffected_reconnect_before[camera_id]
            for camera_id in unaffected_ids
        }
        unaffected_sessions_after = {
            str(camera_id): telemetry.latest_session(camera_id)
            for camera_id in unaffected_ids
        }
        cycle_batch_latencies = telemetry.batch_latencies_ms[batch_offset:]
        return MultiStreamOutageEvidence(
            cycle_index=cycle_index,
            target_camera_id=target,
            disconnect_detection_ms=round(
                (disconnect_seen_at - outage_started) * 1000.0,
                3,
            ),
            publisher_offline_ms=round(
                (outage_ended - outage_started) * 1000.0,
                3,
            ),
            reconnect_elapsed_ms=self._elapsed_ms(reconnect_started),
            target_reconnect_count_before=target_reconnect_before,
            target_reconnect_count_after=target_reconnect_after,
            target_session_before=target_session_before,
            target_session_after=target_session_after,
            target_results_during_outage=counts_during_outage[target],
            unaffected_result_counts={
                str(camera_id): counts_during_outage[camera_id]
                for camera_id in unaffected_ids
            },
            unaffected_reconnect_deltas=unaffected_reconnect_deltas,
            unaffected_sessions_before={
                str(camera_id): unaffected_sessions_before[camera_id]
                for camera_id in unaffected_ids
            },
            unaffected_sessions_after=unaffected_sessions_after,
            unaffected_maximum_gap_ms={
                str(camera_id): unaffected_gaps[camera_id]
                for camera_id in unaffected_ids
            },
            maximum_batch_latency_ms=round(
                max(cycle_batch_latencies, default=0.0),
                3,
            ),
            manager_reconnecting_seen=True,
            emergency_maintained=emergency_maintained,
            publisher_pid_before=publisher_pid_before,
            publisher_pid_after=publisher_pid_after,
        )

    def _collect_phase(
        self,
        detector: Any,
        telemetry: MultiStreamRuntimeTelemetry,
        *,
        camera_ids: tuple[int, ...],
        minimum_per_camera: int,
        timeout_sec: float,
        poll_interval_sec: float,
        phase: str,
        status_predicate: Callable[[dict[str, Any]], bool],
    ) -> MultiStreamPhaseEvidence:
        offsets = telemetry.offsets(camera_ids)
        batch_offset = len(telemetry.batch_latencies_ms)
        deadline = self._monotonic() + timeout_sec
        latest_status: dict[str, Any] = {}
        while self._monotonic() < deadline:
            latest_status = self._pump(detector, telemetry)
            if not status_predicate(latest_status):
                raise MultiStreamRTSPFailoverError(
                    f"{phase} backend state changed unexpectedly: {latest_status}"
                )
            counts = telemetry.counts_since(offsets)
            if all(counts[camera_id] >= minimum_per_camera for camera_id in camera_ids):
                latencies = telemetry.batch_latencies_ms[batch_offset:]
                return MultiStreamPhaseEvidence(
                    phase=phase,
                    result_counts={
                        str(camera_id): counts[camera_id]
                        for camera_id in camera_ids
                    },
                    session_ids={
                        str(camera_id): telemetry.latest_session(camera_id)
                        for camera_id in camera_ids
                    },
                    maximum_batch_latency_ms=round(max(latencies, default=0.0), 3),
                    backend_status=latest_status,
                )
            self._sleep(poll_interval_sec)
        raise MultiStreamRTSPFailoverError(
            f"{phase} timed out after {timeout_sec}s; "
            f"counts={telemetry.counts_since(offsets)}, status={latest_status}"
        )

    def _wait_for_recovery(
        self,
        detector: Any,
        telemetry: MultiStreamRuntimeTelemetry,
        *,
        timeout_sec: float,
        poll_interval_sec: float,
    ) -> None:
        deadline = self._monotonic() + timeout_sec
        latest_status: dict[str, Any] = {}
        while self._monotonic() < deadline:
            latest_status = self._pump(detector, telemetry)
            if self._is_recovered(latest_status):
                return
            self._sleep(poll_interval_sec)
        raise MultiStreamRTSPFailoverError(
            "automatic production backend recovery timed out: "
            f"{latest_status}"
        )

    def _pump(
        self,
        detector: Any,
        telemetry: MultiStreamRuntimeTelemetry,
    ) -> dict[str, Any]:
        started = self._monotonic()
        results = detector.detect_all()
        elapsed_ms = self._elapsed_ms(started)
        status = dict(detector.backend_status)
        telemetry.record_batch(results, status, elapsed_ms=elapsed_ms)
        return status

    def _sample_resources(self, label: str, video: Any) -> SoakResourceSnapshot:
        try:
            return self._resource_sampler(
                label,
                video.gpu_device_index,
                video.gpu_telemetry_providers,
            )
        except Exception as exc:
            return SoakResourceSnapshot(
                label=label,
                rss_bytes=None,
                thread_count=None,
                gpu_available=False,
                gpu_provider="unavailable",
                gpu_memory_scope="unavailable",
                gpu_memory_used_bytes=None,
                gpu_memory_total_bytes=None,
                torch_cuda_available=False,
                torch_allocated_bytes=None,
                torch_reserved_bytes=None,
                handle_count=None,
                errors=(f"resource sampler failed: {exc}",),
            )

    def _wait_for_process_exit(
        self,
        pids: set[int],
        *,
        timeout_sec: float,
        poll_interval_sec: float,
    ) -> bool:
        if not pids:
            return True
        try:
            import psutil
        except Exception:
            return False
        deadline = self._monotonic() + timeout_sec
        while self._monotonic() < deadline:
            if not any(psutil.pid_exists(pid) for pid in pids):
                return True
            self._sleep(poll_interval_sec)
        return not any(psutil.pid_exists(pid) for pid in pids)

    def _elapsed_ms(self, started_at: float) -> float:
        return round((self._monotonic() - started_at) * 1000.0, 3)

    @staticmethod
    def _is_production(status: dict[str, Any]) -> bool:
        return bool(
            status.get("admission") == "production"
            and status.get("acceptance") == "passed"
            and status.get("degraded") is False
        )

    @staticmethod
    def _is_emergency(status: dict[str, Any], backend: str) -> bool:
        return bool(
            status.get("backend") == backend
            and status.get("admission") == "emergency"
            and status.get("acceptance") == "passed"
            and status.get("degraded") is True
        )

    @classmethod
    def _is_recovered(cls, status: dict[str, Any]) -> bool:
        return bool(
            cls._is_production(status)
            and status.get("recovery", {}).get("state") == "recovered"
        )

    @staticmethod
    def _manager_status(manager: Any) -> tuple[dict[str, Any], ...]:
        getter = getattr(manager, "get_status", None)
        if not callable(getter):
            return ()
        return tuple(dict(item) for item in getter())

    @classmethod
    def _status_by_camera(cls, manager: Any) -> dict[int, dict[str, Any]]:
        return {
            int(item.get("channel_id")): item
            for item in cls._manager_status(manager)
        }

    @classmethod
    def _manager_is_stopped(cls, manager: Any) -> bool:
        rows = cls._manager_status(manager)
        monitor = getattr(manager, "_monitor_thread", None)
        return bool(
            all(
                not row.get("is_running") and not row.get("is_reconnecting")
                for row in rows
            )
            and (monitor is None or not monitor.is_alive())
        )

    @staticmethod
    def _capture_worker_pids(manager: Any) -> set[int]:
        getter = getattr(manager, "get_all_channels", None)
        if not callable(getter):
            return set()
        pids: set[int] = set()
        for info in getter().values():
            process = getattr(info, "_process", None)
            pid = getattr(process, "pid", None)
            if pid:
                pids.add(int(pid))
        return pids

    @staticmethod
    def _publisher_pid(fixture: Any, index: int) -> int:
        publishers = getattr(fixture, "_publishers", ())
        if 0 <= index < len(publishers):
            process = publishers[index]
            pid = getattr(process, "pid", None)
            if pid:
                return int(pid)
        pids = list(getattr(fixture, "publisher_pids", ()))
        return int(pids[index]) if 0 <= index < len(pids) else 0

    @staticmethod
    def _record_fixture_pids(fixture: Any, target: set[int]) -> None:
        target.update(int(pid) for pid in fixture.publisher_pids if pid)
        if fixture.server_pid:
            target.add(int(fixture.server_pid))

    @staticmethod
    def _maximum_window_gap_ms(
        records: tuple[Any, ...],
        *,
        start_index: int,
        window_start: float,
        window_end: float,
    ) -> float:
        timestamps = [window_start]
        timestamps.extend(
            record.observed_monotonic for record in records[start_index:]
        )
        timestamps.append(window_end)
        return round(
            max(
                (
                    (current - previous) * 1000.0
                    for previous, current in zip(timestamps, timestamps[1:])
                ),
                default=0.0,
            ),
            3,
        )


__all__ = [
    "MultiStreamRTSPFailoverError",
    "MultiStreamRTSPScenarioRuntime",
]
