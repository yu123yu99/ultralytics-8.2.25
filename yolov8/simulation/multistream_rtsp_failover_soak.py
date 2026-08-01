"""Real four-stream RTSP isolation acceptance under one backend fault."""

from __future__ import annotations

import logging
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Callable

from yolov8.core.inference.inference_gateway import InferenceGateway
from yolov8.core.local_rtsp_fixture import LocalRTSPFixture, LocalRTSPFixtureConfig
from yolov8.core.multi_camera_config import MultiCameraSettings
from yolov8.core.multi_camera_detector import MultiCameraDetector
from yolov8.core.rtsp_stream_manager import RTSPStreamManager
from yolov8.simulation.backend_failover_soak_report import build_resource_trend
from yolov8.simulation.backend_failover_soak_resources import (
    ResourceSampler,
    SoakResourceSnapshot,
    sample_soak_resources,
)
from yolov8.simulation.multistream_rtsp_failover_config import (
    MultiStreamRTSPFailoverSettings,
    build_multistream_rtsp_config_overlay,
)
from yolov8.simulation.multistream_rtsp_failover_fixture import (
    allocate_loopback_port,
    cleanup_fixture_work_dir,
    is_loopback_url,
)
from yolov8.simulation.multistream_rtsp_failover_report import (
    MultiStreamOutageEvidence,
    MultiStreamPhaseEvidence,
    MultiStreamRTSPFailoverReport,
    build_multistream_rtsp_checks,
)
from yolov8.simulation.multistream_rtsp_failover_scenario import (
    MultiStreamRTSPFailoverError,
    MultiStreamRTSPScenarioRuntime,
)
from yolov8.simulation.multistream_rtsp_failover_runtime import (
    MultiStreamRuntimeTelemetry,
    summarize_multistream_continuity,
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


FixtureFactory = Callable[[LocalRTSPFixtureConfig], Any]
DetectorFactory = Callable[..., Any]
ManagerFactory = Callable[..., Any]
PortAllocator = Callable[[str], int]


class MultiStreamRTSPFailoverRunner(MultiStreamRTSPScenarioRuntime):
    """Exercise one failed RTSP publisher while peer streams keep inferring."""

    def __init__(
        self,
        config: Any,
        *,
        engine_factory: EngineFactory = FaultInjectingInferenceEngine,
        detector_factory: DetectorFactory = MultiCameraDetector,
        manager_factory: ManagerFactory = RTSPStreamManager,
        fixture_factory: FixtureFactory = LocalRTSPFixture,
        resource_sampler: ResourceSampler = sample_soak_resources,
        port_allocator: PortAllocator | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        logger: logging.Logger | None = None,
    ) -> None:
        self._config = config
        self._engine_factory = engine_factory
        self._detector_factory = detector_factory
        self._manager_factory = manager_factory
        self._fixture_factory = fixture_factory
        self._resource_sampler = resource_sampler
        self._port_allocator = port_allocator or allocate_loopback_port
        self._monotonic = monotonic
        self._sleep = sleep
        self._logger = logger or logging.getLogger(__name__)

    def run(self) -> MultiStreamRTSPFailoverReport:
        started_at = self._monotonic()
        drill_settings = RealBackendFailoverDrillSettings.from_config(self._config)
        settings = MultiStreamRTSPFailoverSettings.from_config(self._config)
        overlay = build_multistream_rtsp_config_overlay(
            self._config,
            drill_settings,
            settings,
        )
        policy = validate_real_failover_policy(overlay, drill_settings)
        production_artifacts = {
            candidate.artifact
            for candidate in policy.candidates
            if candidate.enabled
            and candidate.admission == "production"
            and candidate.acceptance == "passed"
        }
        fault_gate = ProductionFaultGate(production_artifacts)
        config_before = config_fingerprint(self._config)
        if not config_before["verified"]:
            raise MultiStreamRTSPFailoverError(
                "multi-stream RTSP soak requires an existing source config file "
                "for integrity verification"
            )

        rtsp = settings.rtsp
        video = rtsp.video
        camera_ids = tuple(range(settings.stream_count))
        unaffected_ids = tuple(
            camera_id
            for camera_id in camera_ids
            if camera_id != settings.target_stream_index
        )
        port = rtsp.port or self._port_allocator(rtsp.bind_host)
        work_root_existed = rtsp.work_root.exists()
        rtsp.work_root.mkdir(parents=True, exist_ok=True)
        work_dir = Path(
            tempfile.mkdtemp(
                prefix="multistream-rtsp-backend-soak-",
                dir=str(rtsp.work_root),
            )
        ).resolve()
        fixture_config = LocalRTSPFixtureConfig(
            mediamtx_bin=rtsp.mediamtx_bin,
            ffmpeg_bin=rtsp.ffmpeg_bin,
            source_image=str(rtsp.source_image),
            work_dir=str(work_dir),
            bind_host=rtsp.bind_host,
            port=port,
            width=rtsp.fixture_width,
            height=rtsp.fixture_height,
            fixture_fps=rtsp.fixture_fps,
            fixture_frame_count=rtsp.fixture_frame_count,
            keyframe_interval=rtsp.keyframe_interval,
            stream_count=settings.stream_count,
            path_prefix=rtsp.path_prefix,
            server_ready_timeout_sec=rtsp.server_ready_timeout_sec,
            publisher_ready_sec=rtsp.publisher_ready_sec,
            publisher_ready_timeout_sec=rtsp.publisher_ready_timeout_sec,
            publisher_probe_timeout_sec=rtsp.publisher_probe_timeout_sec,
            publisher_probe_interval_sec=rtsp.publisher_probe_interval_sec,
            process_stop_timeout_sec=rtsp.process_stop_timeout_sec,
        )

        telemetry = MultiStreamRuntimeTelemetry(monotonic=self._monotonic)
        fixture = self._fixture_factory(fixture_config)
        manager: Any = None
        engine: Any = None
        detector: Any = None
        sources: tuple[str, ...] = ()
        baseline: MultiStreamPhaseEvidence | None = None
        degraded: MultiStreamPhaseEvidence | None = None
        recovered: MultiStreamPhaseEvidence | None = None
        cycles: list[MultiStreamOutageEvidence] = []
        resources: list[SoakResourceSnapshot] = []
        capture_worker_pids: set[int] = set()
        fixture_pids: set[int] = set()
        cleanup_errors: list[str] = []
        final_stream_status: tuple[dict[str, Any], ...] = ()
        failover_elapsed_ms = 0.0
        recovery_elapsed_ms = 0.0
        startup_stability: dict[str, Any] = {}
        detector_cleaned = False
        manager_cleaned = False
        engine_cleaned = False
        capture_children_cleaned = True
        fixture_children_cleaned = True
        temporary_artifacts_cleaned = False
        loopback_only = False

        gateway_before = InferenceGateway.get_existing_instance()
        gateway_restore_config = (
            gateway_before.config if gateway_before is not None else self._config
        )
        from yolov8.core.hardware_watchdog import HardwareWatchdog

        watchdog_existed = HardwareWatchdog.get_existing_instance() is not None

        try:
            fixture.start()
            sources = tuple(fixture.urls)
            loopback_only = bool(
                len(sources) == settings.stream_count
                and all(
                    is_loopback_url(source, rtsp.bind_host) for source in sources
                )
            )
            self._record_fixture_pids(fixture, fixture_pids)

            manager = self._manager_factory(
                cfg=overlay,
                namespace=f"multistream_soak_{os.getpid():x}",
            )
            engine = self._engine_factory(overlay, fault_gate)
            detector = self._detector_factory(
                model_path=None,
                camera_sources=sources,
                rtsp_manager=manager,
                config_manager=overlay,
                inference_engine=engine,
                settings=MultiCameraSettings.from_config(overlay),
            )
            detector.start()
            startup_stability = self._wait_for_stream_stability(
                detector,
                manager,
                telemetry,
                settings=settings,
                camera_ids=camera_ids,
            )
            baseline = self._collect_phase(
                detector,
                telemetry,
                camera_ids=camera_ids,
                minimum_per_camera=settings.baseline_results_per_stream,
                timeout_sec=video.startup_timeout_sec,
                poll_interval_sec=settings.poll_interval_sec,
                phase="baseline",
                status_predicate=self._is_production,
            )
            resources.append(self._sample_resources("baseline_after_warmup", video))
            capture_worker_pids.update(self._capture_worker_pids(manager))

            fault_gate.enable()
            transition_started = self._monotonic()
            transition_status = detector.reload_backend_policy()
            failover_elapsed_ms = self._elapsed_ms(transition_started)
            if not self._is_emergency(
                transition_status,
                drill_settings.emergency_backend,
            ):
                raise MultiStreamRTSPFailoverError(
                    "backend policy reload did not select the accepted emergency "
                    f"backend: {transition_status}"
                )
            degraded = self._collect_phase(
                detector,
                telemetry,
                camera_ids=camera_ids,
                minimum_per_camera=settings.degraded_results_per_stream,
                timeout_sec=settings.phase_timeout_sec,
                poll_interval_sec=settings.poll_interval_sec,
                phase="degraded",
                status_predicate=lambda status: self._is_emergency(
                    status,
                    drill_settings.emergency_backend,
                ),
            )

            for cycle_index in range(1, settings.outage_cycles + 1):
                cycle = self._run_outage_cycle(
                    cycle_index=cycle_index,
                    detector=detector,
                    manager=manager,
                    fixture=fixture,
                    telemetry=telemetry,
                    settings=settings,
                    camera_ids=camera_ids,
                    unaffected_ids=unaffected_ids,
                    emergency_backend=drill_settings.emergency_backend,
                    fixture_pids=fixture_pids,
                    capture_worker_pids=capture_worker_pids,
                )
                cycles.append(cycle)
                resources.append(
                    self._sample_resources(f"degraded_cycle_{cycle_index}", video)
                )

            fault_gate.disable()
            recovery_started = self._monotonic()
            self._wait_for_recovery(
                detector,
                telemetry,
                timeout_sec=drill_settings.recovery_timeout_sec,
                poll_interval_sec=settings.poll_interval_sec,
            )
            recovery_elapsed_ms = self._elapsed_ms(recovery_started)
            recovered = self._collect_phase(
                detector,
                telemetry,
                camera_ids=camera_ids,
                minimum_per_camera=settings.recovered_results_per_stream,
                timeout_sec=settings.phase_timeout_sec,
                poll_interval_sec=settings.poll_interval_sec,
                phase="recovered",
                status_predicate=self._is_recovered,
            )
            resources.append(self._sample_resources("recovered_round_1", video))
            resources.append(self._sample_resources("final_recovered", video))
            final_stream_status = self._manager_status(manager)
            capture_worker_pids.update(self._capture_worker_pids(manager))
            self._record_fixture_pids(fixture, fixture_pids)
        finally:
            fault_gate.disable()
            if detector is not None:
                try:
                    detector_cleaned = bool(detector.close())
                except Exception as exc:
                    cleanup_errors.append(f"multi-camera detector cleanup failed: {exc}")
                    self._logger.error(
                        "Multi-stream detector cleanup failed: %s",
                        exc,
                        exc_info=True,
                    )
            if manager is not None:
                capture_worker_pids.update(self._capture_worker_pids(manager))
                try:
                    manager.stop_all()
                    manager_cleaned = self._manager_is_stopped(manager)
                except Exception as exc:
                    cleanup_errors.append(f"RTSP manager cleanup failed: {exc}")
                    self._logger.error(
                        "Multi-stream RTSP manager cleanup failed: %s",
                        exc,
                        exc_info=True,
                    )
            if engine is not None:
                try:
                    engine.release()
                    engine_cleaned = True
                except Exception as exc:
                    cleanup_errors.append(f"inference engine cleanup failed: {exc}")
                    self._logger.error(
                        "Multi-stream inference engine cleanup failed: %s",
                        exc,
                        exc_info=True,
                    )
            self._record_fixture_pids(fixture, fixture_pids)
            try:
                fixture.stop()
            except Exception as exc:
                cleanup_errors.append(f"RTSP fixture cleanup failed: {exc}")
                self._logger.error(
                    "Multi-stream RTSP fixture cleanup failed: %s",
                    exc,
                    exc_info=True,
                )
            capture_children_cleaned = self._wait_for_process_exit(
                capture_worker_pids,
                timeout_sec=video.stop_timeout_sec,
                poll_interval_sec=settings.poll_interval_sec,
            )
            fixture_children_cleaned = self._wait_for_process_exit(
                fixture_pids,
                timeout_sec=video.stop_timeout_sec,
                poll_interval_sec=settings.poll_interval_sec,
            )
            if not capture_children_cleaned:
                cleanup_errors.append(
                    f"capture workers still alive: {sorted(capture_worker_pids)}"
                )
            if not fixture_children_cleaned:
                cleanup_errors.append(
                    f"RTSP fixture processes still alive: {sorted(fixture_pids)}"
                )
            temporary_artifacts_cleaned = cleanup_fixture_work_dir(work_dir)
            if not temporary_artifacts_cleaned:
                cleanup_errors.append(f"temporary fixture artifacts remain: {work_dir}")
            if not work_root_existed:
                try:
                    rtsp.work_root.rmdir()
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

        if baseline is None or degraded is None or recovered is None:
            raise MultiStreamRTSPFailoverError(
                "multi-stream RTSP acceptance did not complete all backend phases"
            )

        detector_error_count = 0
        if detector is not None:
            try:
                detector_error_count = int(
                    detector.get_statistics().get("error_count", 0) or 0
                )
            except Exception as exc:
                cleanup_errors.append(f"detector statistics unavailable: {exc}")
        if detector_error_count:
            cleanup_errors.append(
                f"multi-camera detector inference errors: {detector_error_count}"
            )
        runtime_errors = tuple(cleanup_errors)
        continuity = summarize_multistream_continuity(
            telemetry.records,
            camera_ids,
        )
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
        checks = build_multistream_rtsp_checks(
            settings=settings,
            expected_emergency_backend=drill_settings.emergency_backend,
            baseline=baseline,
            degraded=degraded,
            recovered=recovered,
            cycles=tuple(cycles),
            continuity=continuity,
            resource_trend=resource_trend,
            failover_elapsed_ms=failover_elapsed_ms,
            recovery_elapsed_ms=recovery_elapsed_ms,
            startup_stability=startup_stability,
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
            detector_cleaned=detector_cleaned,
            manager_cleaned=manager_cleaned,
            engine_cleaned=engine_cleaned,
            capture_children_cleaned=capture_children_cleaned,
            fixture_children_cleaned=fixture_children_cleaned,
            temporary_artifacts_cleaned=temporary_artifacts_cleaned,
        )
        elapsed_ms = self._elapsed_ms(started_at)
        return MultiStreamRTSPFailoverReport(
            passed=all(check.passed for check in checks),
            sources=sources,
            expected_emergency_backend=drill_settings.emergency_backend,
            stream_count=settings.stream_count,
            target_stream_index=settings.target_stream_index,
            cycles_requested=settings.outage_cycles,
            cycles_completed=len(cycles),
            failover_elapsed_ms=failover_elapsed_ms,
            recovery_elapsed_ms=recovery_elapsed_ms,
            startup_stability=startup_stability,
            baseline=baseline,
            degraded=degraded,
            recovered=recovered,
            cycles=tuple(cycles),
            continuity=continuity,
            resources=resource_snapshots,
            resource_trend=resource_trend,
            final_stream_status=final_stream_status,
            fixture={
                "bind_host": rtsp.bind_host,
                "port": port,
                "path_prefix": rtsp.path_prefix,
                "stream_count": settings.stream_count,
                "loopback_only": loopback_only,
                "managed_process_ids": sorted(fixture_pids),
                "processes_cleaned": fixture_children_cleaned,
                "temporary_work_dir": str(work_dir),
                "temporary_artifacts_cleaned": temporary_artifacts_cleaned,
            },
            fault_injection={
                "scope": "shared_process_local_model_loader",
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
                "temporary_fixture_artifacts_cleaned": temporary_artifacts_cleaned,
                "model_loaded": True,
                "real_inference_executed": True,
                "production_multi_camera_runtime_executed": True,
                "shared_inference_engine": True,
                "shared_memory_capture_executed": True,
                "runtime_integrations_enabled": video.runtime_integrations_enabled,
                "temporary_config": "memory_only",
            },
            elapsed_ms=elapsed_ms,
        )

def run_multistream_rtsp_backend_failover_soak(
    config: Any,
    *,
    logger: logging.Logger | None = None,
) -> MultiStreamRTSPFailoverReport:
    """Run the explicitly requested local four-stream combined acceptance."""

    return MultiStreamRTSPFailoverRunner(config, logger=logger).run()


__all__ = [
    "MultiStreamRTSPFailoverError",
    "MultiStreamRTSPFailoverReport",
    "MultiStreamRTSPFailoverRunner",
    "run_multistream_rtsp_backend_failover_soak",
]
