"""Real backend failover acceptance through the production video runtime."""

from __future__ import annotations

import logging
import time
from typing import Any, Callable

from yolov8.core.inference.inference_gateway import InferenceGateway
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
from yolov8.simulation.video_backend_failover_config import (
    VideoBackendFailoverSettings,
    build_video_drill_config_overlay,
)
from yolov8.simulation.video_backend_failover_report import (
    VideoBackendFailoverReport,
    VideoRoundEvidence,
    build_phase_evidence,
    build_video_checks,
    summarize_frame_continuity,
)
from yolov8.simulation.video_backend_failover_runtime import (
    VideoRuntimeTelemetry,
)


class VideoBackendFailoverError(RuntimeError):
    """Raised when the production video acceptance cannot safely complete."""


VideoThreadFactory = Callable[..., VideoThread]


class VideoBackendFailoverRunner:
    """Drive real failover and recovery while ``VideoThread`` consumes frames."""

    def __init__(
        self,
        config: Any,
        *,
        engine_factory: EngineFactory = FaultInjectingInferenceEngine,
        video_thread_factory: VideoThreadFactory = VideoThread,
        resource_sampler: ResourceSampler = sample_soak_resources,
        event_pump: Callable[[], None] | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        logger: logging.Logger | None = None,
    ) -> None:
        self._config = config
        self._engine_factory = engine_factory
        self._video_thread_factory = video_thread_factory
        self._resource_sampler = resource_sampler
        self._event_pump = event_pump
        self._monotonic = monotonic
        self._sleep = sleep
        self._logger = logger or logging.getLogger(__name__)
        self._qt_application = None

    def run(self) -> VideoBackendFailoverReport:
        started_at = self._monotonic()
        drill_settings = RealBackendFailoverDrillSettings.from_config(self._config)
        video_settings = VideoBackendFailoverSettings.from_config(self._config)
        overlay = build_video_drill_config_overlay(
            self._config,
            drill_settings,
            video_settings,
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
            raise VideoBackendFailoverError(
                "real video soak requires an existing source config file for integrity verification"
            )

        self._ensure_event_pump()
        telemetry = VideoRuntimeTelemetry(monotonic=self._monotonic)
        gateway_before = InferenceGateway.get_existing_instance()
        gateway_restore_config = (
            gateway_before.config if gateway_before is not None else self._config
        )
        from yolov8.core.hardware_watchdog import HardwareWatchdog

        watchdog_existed = HardwareWatchdog.get_existing_instance() is not None
        thread = self._video_thread_factory(
            engine_factory=lambda config: self._engine_factory(config, fault_gate)
        )
        thread._config = overlay
        thread.set_source(str(video_settings.source))
        thread.set_show_frames(False)
        thread.set_runtime_integrations_enabled(
            video_settings.runtime_integrations_enabled
        )
        self._connect_telemetry(thread, telemetry)

        resources: list[SoakResourceSnapshot] = []
        rounds: list[VideoRoundEvidence] = []
        capture_worker_pids: set[int] = set()
        cleanup_errors: list[str] = []
        final_stream_status: dict[str, Any] = {}
        baseline = None
        thread_cleaned = False
        capture_children_cleaned = True
        try:
            thread.start()
            self._wait_until(
                thread,
                telemetry,
                lambda: (
                    telemetry.frame_count >= video_settings.baseline_frames
                    and self._is_production(telemetry.latest_backend_status)
                ),
                timeout_sec=video_settings.startup_timeout_sec,
                poll_interval_sec=video_settings.poll_interval_sec,
                phase="baseline video startup",
            )
            baseline_end = telemetry.frame_count
            baseline = build_phase_evidence(
                phase="baseline",
                round_index=0,
                frames=telemetry.frames[:baseline_end],
                status=telemetry.latest_backend_status,
            )
            resources.append(
                self._sample_resources("baseline_after_warmup", video_settings)
            )
            capture_worker_pids.update(self._capture_worker_pids(thread))

            for round_index in range(1, video_settings.rounds + 1):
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
                    timeout_sec=video_settings.phase_timeout_sec,
                    poll_interval_sec=video_settings.poll_interval_sec,
                    phase=f"emergency transition round {round_index}",
                )
                failover_elapsed_ms = round(
                    (self._monotonic() - failover_started) * 1000.0,
                    3,
                )
                degraded_start = telemetry.frame_count
                self._wait_for_phase_frames(
                    thread,
                    telemetry,
                    start_count=degraded_start,
                    target=video_settings.frames_per_phase,
                    timeout_sec=video_settings.phase_timeout_sec,
                    poll_interval_sec=video_settings.poll_interval_sec,
                    state_predicate=lambda: self._is_emergency(
                        telemetry.latest_backend_status,
                        drill_settings.emergency_backend,
                    ),
                    phase=f"degraded video round {round_index}",
                )
                degraded_end = telemetry.frame_count
                degraded_status = telemetry.latest_backend_status
                degraded = build_phase_evidence(
                    phase="degraded",
                    round_index=round_index,
                    frames=telemetry.frames[degraded_start:degraded_end],
                    status=degraded_status,
                )
                resources.append(
                    self._sample_resources(
                        f"degraded_round_{round_index}",
                        video_settings,
                    )
                )

                fault_gate.disable()
                recovery_started = self._monotonic()
                self._wait_until(
                    thread,
                    telemetry,
                    lambda: self._is_recovered(telemetry.latest_backend_status),
                    timeout_sec=drill_settings.recovery_timeout_sec,
                    poll_interval_sec=video_settings.poll_interval_sec,
                    phase=f"production recovery round {round_index}",
                )
                recovery_elapsed_ms = round(
                    (self._monotonic() - recovery_started) * 1000.0,
                    3,
                )
                recovered_start = telemetry.frame_count
                self._wait_for_phase_frames(
                    thread,
                    telemetry,
                    start_count=recovered_start,
                    target=video_settings.frames_per_phase,
                    timeout_sec=video_settings.phase_timeout_sec,
                    poll_interval_sec=video_settings.poll_interval_sec,
                    state_predicate=lambda: self._is_recovered(
                        telemetry.latest_backend_status
                    ),
                    phase=f"recovered video round {round_index}",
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
                        f"recovered_round_{round_index}",
                        video_settings,
                    )
                )
                if round_index == video_settings.rounds:
                    resources.append(
                        self._sample_resources("final_recovered", video_settings)
                    )
                recovery = recovered_status.get("recovery", {})
                rounds.append(
                    VideoRoundEvidence(
                        round_index=round_index,
                        failover_elapsed_ms=failover_elapsed_ms,
                        recovery_elapsed_ms=recovery_elapsed_ms,
                        fault_attempt_count=(
                            len(fault_gate.attempts) - fault_attempts_before
                        ),
                        degraded=degraded,
                        recovered=recovered,
                        recovery_state=str(recovery.get("state") or ""),
                        recovery_attempt_count=int(
                            recovery.get("attempt_count", 0) or 0
                        ),
                    )
                )
                capture_worker_pids.update(self._capture_worker_pids(thread))

            final_stream_status = self._stream_status(thread)
        finally:
            fault_gate.disable()
            try:
                thread.stop()
                if not thread.wait(int(video_settings.stop_timeout_sec * 1000.0)):
                    cleanup_errors.append("video thread stop timed out")
            except Exception as exc:
                cleanup_errors.append(f"video thread cleanup failed: {exc}")
                self._logger.error(
                    "Video thread cleanup failed: %s", exc, exc_info=True
                )

            thread_cleaned = bool(
                not thread.isRunning()
                and getattr(thread, "_engine", None) is None
                and getattr(thread, "_rtsp_manager", None) is None
            )
            capture_children_cleaned = self._wait_for_process_exit(
                capture_worker_pids,
                timeout_sec=video_settings.stop_timeout_sec,
                poll_interval_sec=video_settings.poll_interval_sec,
            )
            if not capture_children_cleaned:
                cleanup_errors.append(
                    f"capture workers still alive: {sorted(capture_worker_pids)}"
                )
            if not watchdog_existed:
                HardwareWatchdog.shutdown_instance()
            try:
                gateway = InferenceGateway.get_existing_instance()
                if gateway is not None:
                    gateway.update_config(gateway_restore_config)
            except Exception as exc:
                cleanup_errors.append(f"gateway config restore failed: {exc}")
                self._logger.error(
                    "Video failover gateway cleanup failed: %s",
                    exc,
                    exc_info=True,
                )

        if baseline is None:
            raise VideoBackendFailoverError("baseline video phase did not complete")

        frames = telemetry.frames
        frame_totals = summarize_frame_continuity(frames)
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
        checks = build_video_checks(
            video_settings=video_settings,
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
            thread_cleaned=thread_cleaned,
            capture_children_cleaned=capture_children_cleaned,
        )
        elapsed_ms = round((self._monotonic() - started_at) * 1000.0, 3)
        return VideoBackendFailoverReport(
            passed=all(check.passed for check in checks),
            source=str(video_settings.source),
            expected_emergency_backend=drill_settings.emergency_backend,
            rounds_requested=video_settings.rounds,
            rounds_completed=len(rounds),
            frame_totals=frame_totals,
            baseline=baseline,
            rounds=tuple(rounds),
            resources=resource_snapshots,
            resource_trend=resource_trend,
            stream_status=final_stream_status,
            fault_injection={
                "scope": "process_local_model_loader",
                "production_artifact_count": len(production_artifacts),
                "attempt_count": len(fault_gate.attempts),
                "attempted_artifacts": list(fault_gate.attempts),
            },
            config_integrity=config_integrity,
            thresholds=video_settings.as_dict(),
            runtime_overrides=overlay.overrides,
            checks=checks,
            runtime_errors=runtime_errors,
            backend_status_history=telemetry.backend_statuses,
            safety={
                "training_started": False,
                "export_started": False,
                "download_requested": False,
                "network_accessed": False,
                "external_notification_sent": False,
                "output_saved": False,
                "formal_config_written": False,
                "source_artifact_written": False,
                "model_loaded": True,
                "real_inference_executed": True,
                "production_video_thread_executed": True,
                "shared_memory_capture_executed": True,
                "runtime_integrations_enabled": (
                    video_settings.runtime_integrations_enabled
                ),
                "temporary_config": "memory_only",
            },
            elapsed_ms=elapsed_ms,
        )

    def _ensure_event_pump(self) -> None:
        if self._event_pump is not None:
            return
        from PySide6.QtCore import QCoreApplication

        application = QCoreApplication.instance()
        if application is None:
            application = QCoreApplication(["backend-video-soak"])
        self._qt_application = application
        self._event_pump = application.processEvents

    @staticmethod
    def _connect_telemetry(
        thread: VideoThread,
        telemetry: VideoRuntimeTelemetry,
    ) -> None:
        thread.stats_updated.connect(telemetry.on_stats)
        thread.backend_status_changed.connect(telemetry.on_backend_status)
        thread.status_changed.connect(telemetry.on_runtime_state)
        thread.error_occurred.connect(telemetry.on_error)
        thread.backend_policy_reload_succeeded.connect(telemetry.on_reload_succeeded)
        thread.backend_policy_reload_failed.connect(telemetry.on_reload_failed)

    def _wait_for_phase_frames(
        self,
        thread: VideoThread,
        telemetry: VideoRuntimeTelemetry,
        *,
        start_count: int,
        target: int,
        timeout_sec: float,
        poll_interval_sec: float,
        state_predicate: Callable[[], bool],
        phase: str,
    ) -> None:
        self._wait_until(
            thread,
            telemetry,
            lambda: telemetry.frame_count - start_count >= target and state_predicate(),
            timeout_sec=timeout_sec,
            poll_interval_sec=poll_interval_sec,
            phase=phase,
        )

    def _wait_until(
        self,
        thread: VideoThread,
        telemetry: VideoRuntimeTelemetry,
        predicate: Callable[[], bool],
        *,
        timeout_sec: float,
        poll_interval_sec: float,
        phase: str,
    ) -> None:
        deadline = self._monotonic() + timeout_sec
        while self._monotonic() < deadline:
            if self._event_pump is not None:
                self._event_pump()
            if predicate():
                return
            errors = telemetry.errors
            reload_failures = telemetry.reload_failures
            if errors or reload_failures:
                detail = "; ".join(errors + reload_failures)
                raise VideoBackendFailoverError(f"{phase} failed: {detail}")
            states = telemetry.runtime_states
            if states and states[-1] in {"Stopped", "Error"}:
                raise VideoBackendFailoverError(
                    f"{phase} stopped early after {telemetry.frame_count} frames"
                )
            self._sleep(poll_interval_sec)
        raise VideoBackendFailoverError(
            f"{phase} timed out after {timeout_sec}s; "
            f"frames={telemetry.frame_count}, status={telemetry.latest_backend_status}"
        )

    def _sample_resources(
        self,
        label: str,
        settings: VideoBackendFailoverSettings,
    ) -> SoakResourceSnapshot:
        try:
            return self._resource_sampler(
                label,
                settings.gpu_device_index,
                settings.gpu_telemetry_providers,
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
        recovery = status.get("recovery", {})
        return cls._is_production(status) and recovery.get("state") == "recovered"

    @staticmethod
    def _capture_worker_pids(thread: VideoThread) -> set[int]:
        manager = getattr(thread, "_rtsp_manager", None)
        if manager is None:
            return set()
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
    def _stream_status(thread: VideoThread) -> dict[str, Any]:
        manager = getattr(thread, "_rtsp_manager", None)
        getter = getattr(manager, "get_status", None)
        if not callable(getter):
            return {}
        rows = getter()
        return dict(rows[0]) if rows else {}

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


def run_video_backend_failover_soak(
    config: Any,
    *,
    logger: logging.Logger | None = None,
) -> VideoBackendFailoverReport:
    """Run local-only failover acceptance through the production video path."""

    return VideoBackendFailoverRunner(config, logger=logger).run()


__all__ = [
    "VideoBackendFailoverError",
    "VideoBackendFailoverReport",
    "VideoBackendFailoverRunner",
    "run_video_backend_failover_soak",
]
