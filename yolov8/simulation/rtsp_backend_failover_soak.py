"""Combined local RTSP disconnect and real backend failover acceptance."""

from __future__ import annotations

import logging
from ipaddress import ip_address
from pathlib import Path
import socket
import tempfile
import time
from typing import Any, Callable
from urllib.parse import urlparse

from yolov8.core.inference.inference_gateway import InferenceGateway
from yolov8.core.local_rtsp_fixture import (
    LocalRTSPFixture,
    LocalRTSPFixtureConfig,
)
from yolov8.gui.core.video_thread import VideoThread
from yolov8.simulation.backend_failover_soak_report import build_resource_trend
from yolov8.simulation.backend_failover_soak_resources import (
    ResourceSampler,
    SoakResourceSnapshot,
    sample_soak_resources,
)
from yolov8.simulation.real_backend_failover_config import (
    RealBackendFailoverDrillSettings,
)
from yolov8.simulation.real_backend_failover_drill import (
    EngineFactory,
    FaultInjectingInferenceEngine,
    ProductionFaultGate,
    config_fingerprint,
    validate_real_failover_policy,
)
from yolov8.simulation.rtsp_backend_failover_config import (
    RTSPBackendFailoverSettings,
    build_rtsp_drill_config_overlay,
)
from yolov8.simulation.rtsp_backend_failover_report import (
    RTSPBackendFailoverReport,
    RTSPCombinedRoundEvidence,
    build_rtsp_checks,
)
from yolov8.simulation.video_backend_failover_report import (
    build_phase_evidence,
    summarize_frame_continuity,
)
from yolov8.simulation.video_backend_failover_runtime import VideoRuntimeTelemetry
from yolov8.simulation.video_backend_failover_soak import (
    VideoBackendFailoverError,
    VideoBackendFailoverRunner,
    VideoThreadFactory,
)


FixtureFactory = Callable[[LocalRTSPFixtureConfig], LocalRTSPFixture]
PortAllocator = Callable[[str], int]


class RTSPBackendFailoverError(VideoBackendFailoverError):
    """Raised when the combined local RTSP acceptance cannot complete safely."""


class RTSPBackendFailoverRunner(VideoBackendFailoverRunner):
    """Overlap a production backend fault with a controlled RTSP outage."""

    def __init__(
        self,
        config: Any,
        *,
        engine_factory: EngineFactory = FaultInjectingInferenceEngine,
        video_thread_factory: VideoThreadFactory = VideoThread,
        fixture_factory: FixtureFactory = LocalRTSPFixture,
        resource_sampler: ResourceSampler = sample_soak_resources,
        port_allocator: PortAllocator | None = None,
        event_pump: Callable[[], None] | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        logger: logging.Logger | None = None,
    ) -> None:
        super().__init__(
            config,
            engine_factory=engine_factory,
            video_thread_factory=video_thread_factory,
            resource_sampler=resource_sampler,
            event_pump=event_pump,
            monotonic=monotonic,
            sleep=sleep,
            logger=logger,
        )
        self._fixture_factory = fixture_factory
        self._port_allocator = port_allocator or _allocate_loopback_port

    def run(self) -> RTSPBackendFailoverReport:
        started_at = self._monotonic()
        drill_settings = RealBackendFailoverDrillSettings.from_config(self._config)
        settings = RTSPBackendFailoverSettings.from_config(self._config)
        overlay = build_rtsp_drill_config_overlay(
            self._config,
            drill_settings,
            settings,
        )
        policy_settings = validate_real_failover_policy(overlay, drill_settings)
        production_artifacts = {
            candidate.artifact
            for candidate in policy_settings.candidates
            if candidate.enabled
            and candidate.admission == "production"
            and candidate.acceptance == "passed"
        }
        fault_gate = ProductionFaultGate(production_artifacts)
        config_before = config_fingerprint(self._config)
        if not config_before["verified"]:
            raise RTSPBackendFailoverError(
                "combined RTSP soak requires an existing source config file for integrity verification"
            )

        self._ensure_event_pump()
        telemetry = VideoRuntimeTelemetry(monotonic=self._monotonic)
        gateway_before = InferenceGateway.get_existing_instance()
        gateway_restore_config = (
            gateway_before.config if gateway_before is not None else self._config
        )
        from yolov8.core.hardware_watchdog import HardwareWatchdog

        watchdog_existed = HardwareWatchdog.get_existing_instance() is not None
        port = settings.port or self._port_allocator(settings.bind_host)
        work_root_existed = settings.work_root.exists()
        settings.work_root.mkdir(parents=True, exist_ok=True)
        work_dir = Path(
            tempfile.mkdtemp(prefix="rtsp-backend-soak-", dir=str(settings.work_root))
        ).resolve()
        fixture_config = LocalRTSPFixtureConfig(
            mediamtx_bin=settings.mediamtx_bin,
            ffmpeg_bin=settings.ffmpeg_bin,
            source_image=str(settings.source_image),
            work_dir=str(work_dir),
            bind_host=settings.bind_host,
            port=port,
            width=settings.fixture_width,
            height=settings.fixture_height,
            fixture_fps=settings.fixture_fps,
            fixture_frame_count=settings.fixture_frame_count,
            keyframe_interval=settings.keyframe_interval,
            stream_count=1,
            path_prefix=settings.path_prefix,
            server_ready_timeout_sec=settings.server_ready_timeout_sec,
            publisher_ready_sec=settings.publisher_ready_sec,
            publisher_ready_timeout_sec=settings.publisher_ready_timeout_sec,
            publisher_probe_timeout_sec=settings.publisher_probe_timeout_sec,
            publisher_probe_interval_sec=settings.publisher_probe_interval_sec,
            process_stop_timeout_sec=settings.process_stop_timeout_sec,
        )
        fixture = self._fixture_factory(fixture_config)
        thread: VideoThread | None = None
        source_url = ""
        baseline = None
        rounds: list[RTSPCombinedRoundEvidence] = []
        resources: list[SoakResourceSnapshot] = []
        capture_worker_pids: set[int] = set()
        fixture_pids: set[int] = set()
        cleanup_errors: list[str] = []
        final_stream_status: dict[str, Any] = {}
        thread_cleaned = False
        capture_children_cleaned = True
        fixture_children_cleaned = True
        temporary_artifacts_cleaned = False
        loopback_only = False

        try:
            fixture.start()
            source_url = fixture.urls[0]
            loopback_only = _is_loopback_url(source_url, settings.bind_host)
            self._record_fixture_pids(fixture, fixture_pids)

            thread = self._video_thread_factory(
                engine_factory=lambda config: self._engine_factory(config, fault_gate)
            )
            thread._config = overlay
            thread.set_source(source_url)
            thread.set_show_frames(False)
            thread.set_runtime_integrations_enabled(
                settings.video.runtime_integrations_enabled
            )
            self._connect_telemetry(thread, telemetry)
            thread.start()
            self._wait_until(
                thread,
                telemetry,
                lambda: (
                    telemetry.frame_count >= settings.video.baseline_frames
                    and self._is_production(telemetry.latest_backend_status)
                    and self._stream_is_healthy(thread)
                ),
                timeout_sec=settings.video.startup_timeout_sec,
                poll_interval_sec=settings.video.poll_interval_sec,
                phase="baseline local RTSP startup",
            )
            baseline_end = telemetry.frame_count
            baseline = build_phase_evidence(
                phase="baseline",
                round_index=0,
                frames=telemetry.frames[:baseline_end],
                status=telemetry.latest_backend_status,
            )
            resources.append(
                self._sample_resources("baseline_after_warmup", settings.video)
            )
            capture_worker_pids.update(self._capture_worker_pids(thread))

            for round_index in range(1, settings.rounds + 1):
                fault_attempts_before = len(fault_gate.attempts)
                reload_successes_before = len(telemetry.reload_successes)
                fault_gate.enable()
                failover_started = self._monotonic()
                thread.request_backend_policy_reload()
                self._wait_until(
                    thread,
                    telemetry,
                    lambda: (
                        len(telemetry.reload_successes) > reload_successes_before
                        and self._is_emergency(
                            telemetry.latest_backend_status,
                            drill_settings.emergency_backend,
                        )
                    ),
                    timeout_sec=settings.video.phase_timeout_sec,
                    poll_interval_sec=settings.video.poll_interval_sec,
                    phase=f"emergency transition round {round_index}",
                )
                failover_elapsed_ms = self._elapsed_ms(failover_started)
                degraded_start = telemetry.frame_count
                self._wait_for_phase_frames(
                    thread,
                    telemetry,
                    start_count=degraded_start,
                    target=settings.video.frames_per_phase,
                    timeout_sec=settings.video.phase_timeout_sec,
                    poll_interval_sec=settings.video.poll_interval_sec,
                    state_predicate=lambda: self._is_emergency(
                        telemetry.latest_backend_status,
                        drill_settings.emergency_backend,
                    ),
                    phase=f"pre-outage emergency frames round {round_index}",
                )
                degraded_end = telemetry.frame_count
                degraded_before = build_phase_evidence(
                    phase="degraded_before_outage",
                    round_index=round_index,
                    frames=telemetry.frames[degraded_start:degraded_end],
                    status=telemetry.latest_backend_status,
                )
                resources.append(
                    self._sample_resources(
                        f"degraded_round_{round_index}", settings.video
                    )
                )

                status_before = self._stream_status(thread)
                reconnect_count_before = int(
                    status_before.get("reconnect_count", 0) or 0
                )
                session_before = self._latest_session(telemetry)
                publisher_pid_before = self._first_publisher_pid(fixture)
                if publisher_pid_before:
                    fixture_pids.add(publisher_pid_before)
                runtime_state_offset = len(telemetry.runtime_states)
                frames_at_stop = telemetry.frame_count
                outage_started = self._monotonic()
                fixture.stop_publisher(0)
                self._wait_until(
                    thread,
                    telemetry,
                    lambda: (
                        self._stream_is_reconnecting(thread)
                        and "Reconnecting"
                        in telemetry.runtime_states[runtime_state_offset:]
                    ),
                    timeout_sec=settings.video.phase_timeout_sec,
                    poll_interval_sec=settings.video.poll_interval_sec,
                    phase=f"RTSP disconnect detection round {round_index}",
                )
                disconnect_detection_ms = self._elapsed_ms(outage_started)
                self._wait_until(
                    thread,
                    telemetry,
                    lambda: (
                        self._monotonic() - outage_started
                        >= settings.outage_duration_sec
                    ),
                    timeout_sec=(
                        settings.outage_duration_sec
                        + settings.video.phase_timeout_sec
                    ),
                    poll_interval_sec=settings.video.poll_interval_sec,
                    phase=f"controlled publisher outage round {round_index}",
                )
                publisher_offline_ms = self._elapsed_ms(outage_started)
                frames_while_stopped = telemetry.frame_count - frames_at_stop

                reconnect_started = self._monotonic()
                publisher_pid_after = int(fixture.start_publisher(0))
                fixture_pids.add(publisher_pid_after)
                frames_at_restart = telemetry.frame_count
                self._wait_until(
                    thread,
                    telemetry,
                    lambda: (
                        telemetry.frame_count > frames_at_restart
                        and self._stream_reconnected(
                            thread,
                            reconnect_count_before=reconnect_count_before,
                        )
                        and self._latest_session(telemetry) != session_before
                        and self._is_emergency(
                            telemetry.latest_backend_status,
                            drill_settings.emergency_backend,
                        )
                    ),
                    timeout_sec=settings.video.phase_timeout_sec,
                    poll_interval_sec=settings.video.poll_interval_sec,
                    phase=f"RTSP reconnect round {round_index}",
                )
                reconnect_elapsed_ms = self._elapsed_ms(reconnect_started)
                status_after = self._stream_status(thread)
                reconnect_count_after = int(
                    status_after.get("reconnect_count", 0) or 0
                )
                session_after = self._latest_session(telemetry)
                capture_worker_pids.update(self._capture_worker_pids(thread))

                post_reconnect_start = telemetry.frame_count
                self._wait_for_phase_frames(
                    thread,
                    telemetry,
                    start_count=post_reconnect_start,
                    target=settings.video.frames_per_phase,
                    timeout_sec=settings.video.phase_timeout_sec,
                    poll_interval_sec=settings.video.poll_interval_sec,
                    state_predicate=lambda: self._is_emergency(
                        telemetry.latest_backend_status,
                        drill_settings.emergency_backend,
                    ),
                    phase=f"post-reconnect emergency frames round {round_index}",
                )
                post_reconnect_end = telemetry.frame_count
                degraded_after = build_phase_evidence(
                    phase="degraded_after_reconnect",
                    round_index=round_index,
                    frames=telemetry.frames[
                        post_reconnect_start:post_reconnect_end
                    ],
                    status=telemetry.latest_backend_status,
                )
                resources.append(
                    self._sample_resources(
                        f"reconnected_degraded_round_{round_index}",
                        settings.video,
                    )
                )

                fault_gate.disable()
                recovery_started = self._monotonic()
                self._wait_until(
                    thread,
                    telemetry,
                    lambda: self._is_recovered(telemetry.latest_backend_status),
                    timeout_sec=drill_settings.recovery_timeout_sec,
                    poll_interval_sec=settings.video.poll_interval_sec,
                    phase=f"production recovery round {round_index}",
                )
                recovery_elapsed_ms = self._elapsed_ms(recovery_started)
                recovered_start = telemetry.frame_count
                self._wait_for_phase_frames(
                    thread,
                    telemetry,
                    start_count=recovered_start,
                    target=settings.video.frames_per_phase,
                    timeout_sec=settings.video.phase_timeout_sec,
                    poll_interval_sec=settings.video.poll_interval_sec,
                    state_predicate=lambda: self._is_recovered(
                        telemetry.latest_backend_status
                    ),
                    phase=f"recovered frames round {round_index}",
                )
                recovered_end = telemetry.frame_count
                recovered_status = telemetry.latest_backend_status
                recovered = build_phase_evidence(
                    phase="recovered",
                    round_index=round_index,
                    frames=telemetry.frames[recovered_start:recovered_end],
                    status=recovered_status,
                )
                resources.append(
                    self._sample_resources(
                        f"recovered_round_{round_index}", settings.video
                    )
                )
                if round_index == settings.rounds:
                    resources.append(
                        self._sample_resources("final_recovered", settings.video)
                    )
                recovery = recovered_status.get("recovery", {})
                rounds.append(
                    RTSPCombinedRoundEvidence(
                        round_index=round_index,
                        failover_elapsed_ms=failover_elapsed_ms,
                        disconnect_detection_ms=disconnect_detection_ms,
                        publisher_offline_ms=publisher_offline_ms,
                        reconnect_elapsed_ms=reconnect_elapsed_ms,
                        recovery_elapsed_ms=recovery_elapsed_ms,
                        fault_attempt_count=(
                            len(fault_gate.attempts) - fault_attempts_before
                        ),
                        reconnect_count_before=reconnect_count_before,
                        reconnect_count_after=reconnect_count_after,
                        publisher_pid_before=publisher_pid_before,
                        publisher_pid_after=publisher_pid_after,
                        stream_session_before=session_before,
                        stream_session_after=session_after,
                        frames_while_publisher_stopped=frames_while_stopped,
                        manager_reconnecting_seen=True,
                        runtime_reconnecting_seen=(
                            "Reconnecting"
                            in telemetry.runtime_states[runtime_state_offset:]
                        ),
                        degraded_before_outage=degraded_before,
                        degraded_after_reconnect=degraded_after,
                        recovered=recovered,
                        recovery_state=str(recovery.get("state") or ""),
                        recovery_attempt_count=int(
                            recovery.get("attempt_count", 0) or 0
                        ),
                    )
                )
                self._record_fixture_pids(fixture, fixture_pids)
                capture_worker_pids.update(self._capture_worker_pids(thread))

            final_stream_status = self._stream_status(thread)
        finally:
            fault_gate.disable()
            if thread is not None:
                try:
                    thread.stop()
                    if not thread.wait(
                        int(settings.video.stop_timeout_sec * 1000.0)
                    ):
                        cleanup_errors.append("video thread stop timed out")
                except Exception as exc:
                    cleanup_errors.append(f"video thread cleanup failed: {exc}")
                    self._logger.error(
                        "Combined RTSP video thread cleanup failed: %s",
                        exc,
                        exc_info=True,
                    )
                thread_cleaned = bool(
                    not thread.isRunning()
                    and getattr(thread, "_engine", None) is None
                    and getattr(thread, "_rtsp_manager", None) is None
                )
            self._record_fixture_pids(fixture, fixture_pids)
            try:
                fixture.stop()
            except Exception as exc:
                cleanup_errors.append(f"RTSP fixture cleanup failed: {exc}")
                self._logger.error(
                    "Combined RTSP fixture cleanup failed: %s",
                    exc,
                    exc_info=True,
                )

            capture_children_cleaned = self._wait_for_process_exit(
                capture_worker_pids,
                timeout_sec=settings.video.stop_timeout_sec,
                poll_interval_sec=settings.video.poll_interval_sec,
            )
            fixture_children_cleaned = self._wait_for_process_exit(
                fixture_pids,
                timeout_sec=settings.video.stop_timeout_sec,
                poll_interval_sec=settings.video.poll_interval_sec,
            )
            if not capture_children_cleaned:
                cleanup_errors.append(
                    f"capture workers still alive: {sorted(capture_worker_pids)}"
                )
            if not fixture_children_cleaned:
                cleanup_errors.append(
                    f"RTSP fixture processes still alive: {sorted(fixture_pids)}"
                )
            temporary_artifacts_cleaned = _cleanup_fixture_work_dir(work_dir)
            if not temporary_artifacts_cleaned:
                cleanup_errors.append(f"temporary fixture artifacts remain: {work_dir}")
            if not work_root_existed:
                try:
                    settings.work_root.rmdir()
                except OSError:
                    pass
            if not watchdog_existed:
                HardwareWatchdog.shutdown_instance()
            try:
                gateway = InferenceGateway.get_existing_instance()
                if gateway is not None:
                    gateway.update_config(gateway_restore_config)
            except Exception as exc:
                cleanup_errors.append(f"gateway config restore failed: {exc}")
                self._logger.error(
                    "Combined RTSP gateway cleanup failed: %s",
                    exc,
                    exc_info=True,
                )

        if baseline is None:
            raise RTSPBackendFailoverError("baseline local RTSP phase did not complete")

        frame_totals = summarize_frame_continuity(telemetry.frames)
        resource_snapshots = tuple(resources)
        resource_trend = build_resource_trend(resource_snapshots)
        config_after = config_fingerprint(self._config)
        config_integrity = {
            "path": config_before["path"],
            "sha256_before": config_before["sha256"],
            "sha256_after": config_after["sha256"],
            "size_bytes_before": config_before["size_bytes"],
            "size_bytes_after": config_after["size_bytes"],
            "unchanged": config_before == config_after,
        }
        runtime_errors = tuple(
            list(telemetry.errors) + list(telemetry.reload_failures) + cleanup_errors
        )
        checks = build_rtsp_checks(
            settings=settings,
            expected_emergency_backend=drill_settings.emergency_backend,
            baseline=baseline,
            rounds=tuple(rounds),
            frame_totals=frame_totals,
            resource_trend=resource_trend,
            fault_attempt_count=len(fault_gate.attempts),
            runtime_errors=runtime_errors,
            config_unchanged=bool(config_integrity["unchanged"]),
            notifications_disabled=(
                overlay.get(
                    "inference.backend_policy.observability.notifications_enabled"
                )
                is False
            ),
            loopback_only=loopback_only,
            thread_cleaned=thread_cleaned,
            capture_children_cleaned=capture_children_cleaned,
            fixture_children_cleaned=fixture_children_cleaned,
            temporary_artifacts_cleaned=temporary_artifacts_cleaned,
        )
        elapsed_ms = round((self._monotonic() - started_at) * 1000.0, 3)
        return RTSPBackendFailoverReport(
            passed=all(check.passed for check in checks),
            source=source_url,
            expected_emergency_backend=drill_settings.emergency_backend,
            rounds_requested=settings.rounds,
            rounds_completed=len(rounds),
            frame_totals=frame_totals,
            baseline=baseline,
            rounds=tuple(rounds),
            resources=resource_snapshots,
            resource_trend=resource_trend,
            final_stream_status=final_stream_status,
            fixture={
                "bind_host": settings.bind_host,
                "port": port,
                "path_prefix": settings.path_prefix,
                "loopback_only": loopback_only,
                "managed_process_ids": sorted(fixture_pids),
                "processes_cleaned": fixture_children_cleaned,
                "temporary_work_dir": str(work_dir),
                "temporary_artifacts_cleaned": temporary_artifacts_cleaned,
            },
            fault_injection={
                "scope": "process_local_model_loader",
                "production_artifact_count": len(production_artifacts),
                "attempt_count": len(fault_gate.attempts),
                "attempted_artifacts": list(fault_gate.attempts),
            },
            config_integrity=config_integrity,
            thresholds=settings.as_dict(),
            runtime_overrides=overlay.overrides,
            checks=checks,
            runtime_errors=runtime_errors,
            backend_status_history=telemetry.backend_statuses,
            runtime_state_history=telemetry.runtime_states,
            safety={
                "training_started": False,
                "export_started": False,
                "download_requested": False,
                "network_accessed": True,
                "network_scope": "loopback_only",
                "external_network_accessed": False,
                "external_notification_sent": False,
                "output_saved": False,
                "formal_config_written": False,
                "source_artifact_written": False,
                "temporary_fixture_artifacts_written": True,
                "temporary_fixture_artifacts_cleaned": (
                    temporary_artifacts_cleaned
                ),
                "model_loaded": True,
                "real_inference_executed": True,
                "production_video_thread_executed": True,
                "shared_memory_capture_executed": True,
                "runtime_integrations_enabled": (
                    settings.video.runtime_integrations_enabled
                ),
                "temporary_config": "memory_only",
            },
            elapsed_ms=elapsed_ms,
        )

    def _elapsed_ms(self, started_at: float) -> float:
        return round((self._monotonic() - started_at) * 1000.0, 3)

    @classmethod
    def _stream_is_healthy(cls, thread: VideoThread) -> bool:
        status = cls._stream_status(thread)
        return bool(status.get("is_running") and not status.get("is_reconnecting"))

    @classmethod
    def _stream_is_reconnecting(cls, thread: VideoThread) -> bool:
        return bool(cls._stream_status(thread).get("is_reconnecting"))

    @classmethod
    def _stream_reconnected(
        cls,
        thread: VideoThread,
        *,
        reconnect_count_before: int,
    ) -> bool:
        status = cls._stream_status(thread)
        return bool(
            status.get("is_running")
            and not status.get("is_reconnecting")
            and int(status.get("reconnect_count", 0) or 0)
            > reconnect_count_before
        )

    @staticmethod
    def _latest_session(telemetry: VideoRuntimeTelemetry) -> str:
        frames = telemetry.frames
        return frames[-1].stream_session_id if frames else ""

    @staticmethod
    def _first_publisher_pid(fixture: LocalRTSPFixture) -> int:
        pids = fixture.publisher_pids
        return int(pids[0]) if pids else 0

    @classmethod
    def _record_fixture_pids(
        cls,
        fixture: LocalRTSPFixture,
        target: set[int],
    ) -> None:
        target.update(int(pid) for pid in fixture.publisher_pids if pid)
        if fixture.server_pid:
            target.add(int(fixture.server_pid))


def _allocate_loopback_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _is_loopback_url(url: str, expected_host: str) -> bool:
    parsed = urlparse(url)
    try:
        actual_address = ip_address(str(parsed.hostname or ""))
        expected_address = ip_address(expected_host)
    except ValueError:
        return False
    return bool(
        parsed.scheme.lower() == "rtsp"
        and parsed.port is not None
        and actual_address == expected_address
        and actual_address.is_loopback
    )


def _cleanup_fixture_work_dir(work_dir: Path) -> bool:
    """Remove only the exact fixture artifacts created by this acceptance run."""

    try:
        for name in ("rtsp_fixture.mp4", "mediamtx.yml"):
            artifact = (work_dir / name).resolve()
            if artifact.parent != work_dir:
                return False
            artifact.unlink(missing_ok=True)
        work_dir.rmdir()
    except OSError:
        return False
    return not work_dir.exists()


def run_rtsp_backend_failover_soak(
    config: Any,
    *,
    logger: logging.Logger | None = None,
) -> RTSPBackendFailoverReport:
    """Run the explicitly requested loopback RTSP/backend combined acceptance."""

    return RTSPBackendFailoverRunner(config, logger=logger).run()


__all__ = [
    "RTSPBackendFailoverError",
    "RTSPBackendFailoverReport",
    "RTSPBackendFailoverRunner",
    "run_rtsp_backend_failover_soak",
]
