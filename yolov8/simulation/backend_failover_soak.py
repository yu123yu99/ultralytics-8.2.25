"""Repeated real-model failover soak under continuous local inference traffic."""

from __future__ import annotations

import logging
from pathlib import Path
import time
from typing import Any, Callable

from yolov8.core.inference.backend_runtime_status import (
    build_backend_runtime_status,
)
from yolov8.core.inference.inference_engine import InferenceEngine
from yolov8.core.inference.inference_gateway import InferenceGateway
from yolov8.simulation.backend_failover_soak_config import (
    BackendFailoverSoakSettings,
)
from yolov8.simulation.backend_failover_soak_report import (
    BackendFailoverSoakReport,
    SoakRoundEvidence,
    build_resource_trend,
    build_soak_checks,
    summarize_requests,
)
from yolov8.simulation.backend_failover_soak_resources import (
    ResourceSampler,
    SoakResourceSnapshot,
    sample_soak_resources,
)
from yolov8.simulation.backend_failover_soak_traffic import (
    ContinuousInferenceTraffic,
)
from yolov8.simulation.real_backend_failover_config import (
    RealBackendFailoverDrillSettings,
    build_real_drill_config_overlay,
)
from yolov8.simulation.real_backend_failover_drill import (
    EngineFactory,
    FaultInjectingInferenceEngine,
    ProductionFaultGate,
    config_fingerprint,
    validate_real_failover_policy,
)


class BackendFailoverSoakError(RuntimeError):
    """Raised when a soak cannot safely complete its execution contract."""


class BackendFailoverSoakRunner:
    """Orchestrate repeated failover while request workers remain active."""

    def __init__(
        self,
        config: Any,
        *,
        engine_factory: EngineFactory = FaultInjectingInferenceEngine,
        resource_sampler: ResourceSampler = sample_soak_resources,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        logger: logging.Logger | None = None,
    ) -> None:
        self._config = config
        self._engine_factory = engine_factory
        self._resource_sampler = resource_sampler
        self._monotonic = monotonic
        self._sleep = sleep
        self._logger = logger or logging.getLogger(__name__)

    def run(self) -> BackendFailoverSoakReport:
        started_at = self._monotonic()
        drill_settings = RealBackendFailoverDrillSettings.from_config(self._config)
        soak_settings = BackendFailoverSoakSettings.from_config(self._config)
        overlay = build_real_drill_config_overlay(self._config, drill_settings)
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
            raise BackendFailoverSoakError(
                "real soak requires an existing source config file for integrity verification"
            )

        gateway_before = InferenceGateway.get_existing_instance()
        gateway_restore_config = (
            gateway_before.config if gateway_before is not None else self._config
        )
        engine = self._engine_factory(overlay, fault_gate)
        traffic: ContinuousInferenceTraffic | None = None
        resources: list[SoakResourceSnapshot] = []
        rounds: list[SoakRoundEvidence] = []
        cleanup_errors: list[str] = []
        warmup: dict[str, Any] = {}
        try:
            engine.load_model()
            warmup = self._warmup(
                engine,
                drill_settings.image,
                request_count=soak_settings.warmup_requests,
            )
            traffic = ContinuousInferenceTraffic(
                engine,
                drill_settings.image,
                worker_count=soak_settings.worker_count,
                request_interval_sec=soak_settings.request_interval_sec,
                monotonic=self._monotonic,
            )
            traffic.set_phase("baseline", round_index=0)
            traffic.start()
            self._require_phase_volume(
                traffic,
                "baseline",
                round_index=0,
                settings=soak_settings,
            )
            resources.append(
                self._sample_resources("baseline_after_warmup", soak_settings)
            )

            for round_index in range(1, soak_settings.rounds + 1):
                fault_attempts_before = len(fault_gate.attempts)
                traffic.set_phase(
                    "transition_to_emergency",
                    round_index=round_index,
                )
                fault_gate.enable()
                failover_started = self._monotonic()
                engine.load_model()
                failover_elapsed_ms = round(
                    (self._monotonic() - failover_started) * 1000.0,
                    3,
                )
                degraded_status = build_backend_runtime_status(engine)

                traffic.set_phase("degraded", round_index=round_index)
                self._require_phase_volume(
                    traffic,
                    "degraded",
                    round_index=round_index,
                    settings=soak_settings,
                )
                resources.append(
                    self._sample_resources(
                        f"degraded_round_{round_index}",
                        soak_settings,
                    )
                )
                traffic.set_phase(
                    "transition_to_production",
                    round_index=round_index,
                )
                degraded_request_count = self._phase_request_count(
                    traffic,
                    "degraded",
                    round_index,
                )

                fault_gate.disable()
                recovery_started = self._monotonic()
                recovered_status = self._wait_for_recovery(
                    engine,
                    drill_settings,
                )
                recovery_elapsed_ms = round(
                    (self._monotonic() - recovery_started) * 1000.0,
                    3,
                )

                traffic.set_phase("recovered", round_index=round_index)
                self._require_phase_volume(
                    traffic,
                    "recovered",
                    round_index=round_index,
                    settings=soak_settings,
                )
                resources.append(
                    self._sample_resources(
                        f"recovered_round_{round_index}",
                        soak_settings,
                    )
                )
                if round_index == soak_settings.rounds:
                    resources.append(
                        self._sample_resources("final_recovered", soak_settings)
                    )
                traffic.set_phase(
                    "transition_round_complete",
                    round_index=round_index,
                )
                recovered_request_count = self._phase_request_count(
                    traffic,
                    "recovered",
                    round_index,
                )
                rounds.append(
                    self._round_evidence(
                        round_index=round_index,
                        degraded_status=degraded_status,
                        recovered_status=recovered_status,
                        fault_attempt_count=(
                            len(fault_gate.attempts) - fault_attempts_before
                        ),
                        failover_elapsed_ms=failover_elapsed_ms,
                        recovery_elapsed_ms=recovery_elapsed_ms,
                        degraded_request_count=degraded_request_count,
                        recovered_request_count=recovered_request_count,
                    )
                )
        finally:
            fault_gate.disable()
            if traffic is not None:
                cleanup_errors.extend(
                    traffic.stop(
                        join_timeout_sec=soak_settings.worker_join_timeout_sec,
                    )
                )
            try:
                engine.release()
            except Exception as exc:  # pragma: no cover - defensive cleanup
                cleanup_errors.append(f"engine release failed: {exc}")
                self._logger.error(
                    "Backend failover soak engine cleanup failed: %s",
                    exc,
                    exc_info=True,
                )
            try:
                gateway = InferenceGateway.get_existing_instance()
                if gateway is not None:
                    gateway.update_config(gateway_restore_config)
            except Exception as exc:  # pragma: no cover - defensive cleanup
                cleanup_errors.append(f"gateway config restore failed: {exc}")
                self._logger.error(
                    "Backend failover soak gateway cleanup failed: %s",
                    exc,
                    exc_info=True,
                )

        records = traffic.records if traffic is not None else ()
        request_totals, phase_summaries = summarize_requests(
            records,
            detection_reference=int(warmup["detection_reference"]),
            emergency_backend=drill_settings.emergency_backend,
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
        checks = build_soak_checks(
            settings=soak_settings,
            expected_emergency_backend=drill_settings.emergency_backend,
            warmup=warmup,
            request_totals=request_totals,
            phase_summaries=phase_summaries,
            rounds=tuple(rounds),
            resource_trend=resource_trend,
            fault_attempt_count=len(fault_gate.attempts),
            config_unchanged=bool(config_integrity["unchanged"]),
            cleanup_errors=tuple(cleanup_errors),
            notifications_disabled=(
                overlay.get(
                    "inference.backend_policy.observability.notifications_enabled"
                )
                is False
            ),
        )
        elapsed_ms = round((self._monotonic() - started_at) * 1000.0, 3)
        return BackendFailoverSoakReport(
            passed=all(check.passed for check in checks),
            sample_image=str(drill_settings.image),
            expected_emergency_backend=drill_settings.emergency_backend,
            rounds_requested=soak_settings.rounds,
            rounds_completed=len(rounds),
            warmup=warmup,
            request_totals=request_totals,
            phase_summaries=phase_summaries,
            rounds=tuple(rounds),
            resources=resource_snapshots,
            resource_trend=resource_trend,
            fault_injection={
                "scope": "process_local_model_loader",
                "production_artifact_count": len(production_artifacts),
                "attempt_count": len(fault_gate.attempts),
                "attempted_artifacts": list(fault_gate.attempts),
            },
            config_integrity=config_integrity,
            thresholds=soak_settings.as_dict(),
            runtime_overrides=overlay.overrides,
            checks=checks,
            request_errors=tuple(record.error for record in records if record.error)[
                :20
            ],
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
                "continuous_traffic_executed": True,
                "temporary_config": "memory_only",
            },
            elapsed_ms=elapsed_ms,
        )

    def _warmup(
        self,
        engine: InferenceEngine,
        image: Path,
        *,
        request_count: int,
    ) -> dict[str, Any]:
        counts: list[int] = []
        latencies: list[float] = []
        valid_dimensions = True
        for _ in range(request_count):
            started_at = self._monotonic()
            try:
                result = engine.predict(
                    source=str(image),
                    save=False,
                    stream=False,
                    verbose=False,
                )
            except Exception as exc:
                raise BackendFailoverSoakError(
                    f"production warmup inference failed: {exc}"
                ) from exc
            latencies.append(round((self._monotonic() - started_at) * 1000.0, 3))
            counts.append(len(getattr(result, "detections", ()) or ()))
            valid_dimensions = valid_dimensions and bool(
                int(getattr(result, "width", 0) or 0) > 0
                and int(getattr(result, "height", 0) or 0) > 0
            )
        status = build_backend_runtime_status(engine)
        return {
            "request_count": request_count,
            "detection_counts": counts,
            "detection_reference": counts[0],
            "detections_consistent": len(set(counts)) == 1,
            "maximum_latency_ms": round(max(latencies, default=0.0), 3),
            "production_ready": (
                status.get("admission") == "production"
                and status.get("acceptance") == "passed"
                and status.get("degraded") is False
                and valid_dimensions
            ),
            "backend": str(status.get("backend") or ""),
            "device": str(status.get("device") or ""),
            "model_path": str(status.get("model_path") or ""),
        }

    @staticmethod
    def _phase_request_count(
        traffic: ContinuousInferenceTraffic,
        phase: str,
        round_index: int,
    ) -> int:
        return sum(
            1
            for record in traffic.records
            if record.phase == phase and record.round_index == round_index
        )

    def _require_phase_volume(
        self,
        traffic: ContinuousInferenceTraffic,
        phase: str,
        *,
        round_index: int,
        settings: BackendFailoverSoakSettings,
    ) -> None:
        if traffic.wait_for_requests(
            phase,
            round_index=round_index,
            target_count=settings.requests_per_phase,
            timeout_sec=settings.phase_timeout_sec,
        ):
            return
        observed = self._phase_request_count(traffic, phase, round_index)
        raise BackendFailoverSoakError(
            f"continuous traffic timed out in {phase} round {round_index}: "
            f"observed={observed}, required={settings.requests_per_phase}"
        )

    def _wait_for_recovery(
        self,
        engine: InferenceEngine,
        settings: RealBackendFailoverDrillSettings,
    ) -> dict[str, Any]:
        deadline = self._monotonic() + settings.recovery_timeout_sec
        last_status: dict[str, Any] = {}
        while self._monotonic() < deadline:
            last_status = build_backend_runtime_status(engine)
            recovery = last_status.get("recovery", {})
            if (
                last_status.get("admission") == "production"
                and last_status.get("acceptance") == "passed"
                and last_status.get("degraded") is False
                and recovery.get("state") == "recovered"
            ):
                return last_status
            self._sleep(settings.poll_interval_sec)
        recovery = last_status.get("recovery", {})
        raise BackendFailoverSoakError(
            "automatic production recovery timed out during soak: "
            f"backend={last_status.get('backend')}, "
            f"admission={last_status.get('admission')}, "
            f"state={recovery.get('state')}, "
            f"error={recovery.get('last_error')}"
        )

    def _sample_resources(
        self,
        label: str,
        settings: BackendFailoverSoakSettings,
    ) -> SoakResourceSnapshot:
        try:
            return self._resource_sampler(
                label,
                settings.gpu_device_index,
                settings.gpu_telemetry_providers,
            )
        except Exception as exc:  # telemetry failure must remain reportable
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
                errors=(f"resource sampler failed: {exc}",),
            )

    @staticmethod
    def _round_evidence(
        *,
        round_index: int,
        degraded_status: dict[str, Any],
        recovered_status: dict[str, Any],
        fault_attempt_count: int,
        failover_elapsed_ms: float,
        recovery_elapsed_ms: float,
        degraded_request_count: int,
        recovered_request_count: int,
    ) -> SoakRoundEvidence:
        recovery = recovered_status.get("recovery", {})
        return SoakRoundEvidence(
            round_index=round_index,
            degraded_backend=str(degraded_status.get("backend") or ""),
            degraded_device=str(degraded_status.get("device") or ""),
            degraded_model_path=str(degraded_status.get("model_path") or ""),
            degraded_admission=str(degraded_status.get("admission") or ""),
            degraded_acceptance=str(degraded_status.get("acceptance") or ""),
            degraded_state=bool(degraded_status.get("degraded")),
            recovered_backend=str(recovered_status.get("backend") or ""),
            recovered_device=str(recovered_status.get("device") or ""),
            recovered_model_path=str(recovered_status.get("model_path") or ""),
            recovered_admission=str(recovered_status.get("admission") or ""),
            recovered_acceptance=str(recovered_status.get("acceptance") or ""),
            recovered_state=bool(recovered_status.get("degraded")),
            recovery_state=str(recovery.get("state") or ""),
            recovery_attempt_count=int(recovery.get("attempt_count", 0) or 0),
            fault_attempt_count=int(fault_attempt_count),
            failover_elapsed_ms=float(failover_elapsed_ms),
            recovery_elapsed_ms=float(recovery_elapsed_ms),
            degraded_request_count=int(degraded_request_count),
            recovered_request_count=int(recovered_request_count),
        )


def run_backend_failover_soak(
    config: Any,
    *,
    logger: logging.Logger | None = None,
) -> BackendFailoverSoakReport:
    """Run the bounded local-only real-model failover soak."""

    return BackendFailoverSoakRunner(config, logger=logger).run()


__all__ = [
    "BackendFailoverSoakError",
    "BackendFailoverSoakReport",
    "BackendFailoverSoakRunner",
    "run_backend_failover_soak",
]
