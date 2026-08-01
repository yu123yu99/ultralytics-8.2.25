"""Real-model failover and automatic recovery drill for inference backends."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable

from yolov8.core.inference.backend_policy import ProductionBackendPolicy
from yolov8.core.inference.backend_policy_config import (
    ProductionBackendPolicySettings,
)
from yolov8.core.inference.backend_runtime_status import (
    build_backend_runtime_status,
)
from yolov8.core.inference.inference_engine import InferenceEngine
from yolov8.core.inference.inference_gateway import InferenceGateway
from yolov8.simulation.real_backend_failover_config import (
    RealBackendFailoverDrillSettings,
    build_real_drill_config_overlay,
)
from yolov8.utils.common.runtime_paths import CONFIG_PATH_ATTRS


class RealBackendFailoverDrillError(RuntimeError):
    """Raised when a real drill cannot complete its safety contract."""


@dataclass(frozen=True, slots=True)
class RealBackendFailoverDrillCheck:
    """One independently inspectable real-drill assertion."""

    name: str
    passed: bool
    detail: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RealBackendInferenceProbe:
    """Inference evidence captured at one failover phase."""

    phase: str
    backend: str
    device: str
    model_path: str
    admission: str
    acceptance: str
    degraded: bool
    detection_count: int
    image_width: int
    image_height: int
    inference_time_ms: float
    elapsed_ms: float
    status: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["status"] = dict(self.status)
        return payload


@dataclass(frozen=True, slots=True)
class RealBackendFailoverDrillReport:
    """JSON-safe evidence from a real local-model failover drill."""

    passed: bool
    sample_image: str
    expected_emergency_backend: str
    baseline: RealBackendInferenceProbe
    degraded: RealBackendInferenceProbe
    recovered: RealBackendInferenceProbe
    selection_attempts: dict[str, tuple[dict[str, Any], ...]]
    fault_injection: dict[str, Any]
    config_integrity: dict[str, Any]
    runtime_overrides: dict[str, Any]
    checks: tuple[RealBackendFailoverDrillCheck, ...]
    safety: dict[str, Any]
    elapsed_ms: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "mode": "real",
            "passed": self.passed,
            "sample_image": self.sample_image,
            "expected_emergency_backend": self.expected_emergency_backend,
            "baseline": self.baseline.as_dict(),
            "degraded": self.degraded.as_dict(),
            "recovered": self.recovered.as_dict(),
            "selection_attempts": {
                phase: [dict(item) for item in attempts]
                for phase, attempts in self.selection_attempts.items()
            },
            "fault_injection": dict(self.fault_injection),
            "config_integrity": dict(self.config_integrity),
            "runtime_overrides": dict(self.runtime_overrides),
            "checks": [check.as_dict() for check in self.checks],
            "safety": dict(self.safety),
            "elapsed_ms": self.elapsed_ms,
        }


def _normalized_path(path: str | Path) -> str:
    return os.path.normcase(str(Path(path).expanduser().resolve()))


class _ProductionFaultGate:
    """Thread-safe, process-local fault gate for production artifacts only."""

    def __init__(self, artifact_paths: set[Path]) -> None:
        self._artifacts = frozenset(_normalized_path(path) for path in artifact_paths)
        self._enabled = threading.Event()
        self._lock = threading.Lock()
        self._attempts: list[str] = []

    def enable(self) -> None:
        self._enabled.set()

    def disable(self) -> None:
        self._enabled.clear()

    @property
    def enabled(self) -> bool:
        return self._enabled.is_set()

    def should_fail(self, artifact_path: str | Path) -> bool:
        normalized = _normalized_path(artifact_path)
        if not self._enabled.is_set() or normalized not in self._artifacts:
            return False
        with self._lock:
            self._attempts.append(str(Path(artifact_path).resolve()))
        return True

    @property
    def attempts(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._attempts)


class _FaultInjectingInferenceEngine(InferenceEngine):
    """Inference engine that can reject configured production artifacts."""

    def __init__(self, config: Any, fault_gate: _ProductionFaultGate) -> None:
        self._drill_fault_gate = fault_gate
        super().__init__(config)

    def _load_model_candidate(
        self,
        model_path: str,
        *,
        runtime_device: str | None = None,
    ) -> None:
        if self._drill_fault_gate.should_fail(model_path):
            raise RealBackendFailoverDrillError(
                "injected production backend load failure for local drill: "
                f"{model_path}"
            )
        super()._load_model_candidate(
            model_path,
            runtime_device=runtime_device,
        )

    def _new_recovery_shadow_engine(self) -> InferenceEngine:
        return type(self)(self.config, self._drill_fault_gate)


EngineFactory = Callable[[Any, _ProductionFaultGate], InferenceEngine]


class RealBackendFailoverDrillRunner:
    """Exercise production, emergency and recovered inference with real models."""

    def __init__(
        self,
        config: Any,
        *,
        engine_factory: EngineFactory = _FaultInjectingInferenceEngine,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        logger: logging.Logger | None = None,
    ) -> None:
        self._config = config
        self._engine_factory = engine_factory
        self._monotonic = monotonic
        self._sleep = sleep
        self._logger = logger or logging.getLogger(__name__)

    def run(self) -> RealBackendFailoverDrillReport:
        started_at = self._monotonic()
        settings = RealBackendFailoverDrillSettings.from_config(self._config)
        overlay = build_real_drill_config_overlay(self._config, settings)
        policy_settings = self._validate_policy(overlay, settings)
        production_artifacts = {
            candidate.artifact
            for candidate in policy_settings.candidates
            if candidate.enabled
            and candidate.admission == "production"
            and candidate.acceptance == "passed"
        }
        fault_gate = _ProductionFaultGate(production_artifacts)
        config_before = _config_fingerprint(self._config)
        if not config_before["verified"]:
            raise RealBackendFailoverDrillError(
                "real drill requires an existing source config file for integrity verification"
            )

        gateway_before = InferenceGateway.get_existing_instance()
        gateway_restore_config = (
            gateway_before.config if gateway_before is not None else self._config
        )
        engine = self._engine_factory(overlay, fault_gate)
        cleanup_errors: list[str] = []
        try:
            engine.load_model()
            baseline_attempts = _selection_attempts(engine)
            baseline = self._probe(engine, settings.image, phase="baseline")

            fault_gate.enable()
            engine.load_model()
            degraded_attempts = _selection_attempts(engine)
            degraded = self._probe(engine, settings.image, phase="degraded")

            fault_gate.disable()
            self._wait_for_recovery(engine, settings)
            recovered_attempts = _selection_attempts(engine)
            recovered = self._probe(engine, settings.image, phase="recovered")
        finally:
            fault_gate.disable()
            try:
                engine.release()
            except Exception as exc:  # pragma: no cover - defensive cleanup
                cleanup_errors.append(f"engine release failed: {exc}")
                self._logger.error(
                    "Real backend drill engine cleanup failed: %s",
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
                    "Real backend drill gateway cleanup failed: %s",
                    exc,
                    exc_info=True,
                )

        config_after = _config_fingerprint(self._config)
        config_integrity = {
            "path": config_before["path"],
            "sha256_before": config_before["sha256"],
            "sha256_after": config_after["sha256"],
            "size_bytes_before": config_before["size_bytes"],
            "size_bytes_after": config_after["size_bytes"],
            "unchanged": config_before == config_after,
        }
        selection_attempts = {
            "baseline": baseline_attempts,
            "degraded": degraded_attempts,
            "recovered": recovered_attempts,
        }
        checks = self._build_checks(
            settings=settings,
            baseline=baseline,
            degraded=degraded,
            recovered=recovered,
            degraded_attempts=degraded_attempts,
            fault_attempts=fault_gate.attempts,
            config_unchanged=bool(config_integrity["unchanged"]),
            cleanup_errors=cleanup_errors,
        )
        elapsed_ms = round((self._monotonic() - started_at) * 1000.0, 3)
        return RealBackendFailoverDrillReport(
            passed=all(check.passed for check in checks),
            sample_image=str(settings.image),
            expected_emergency_backend=settings.emergency_backend,
            baseline=baseline,
            degraded=degraded,
            recovered=recovered,
            selection_attempts=selection_attempts,
            fault_injection={
                "scope": "process_local_model_loader",
                "production_artifact_count": len(production_artifacts),
                "attempt_count": len(fault_gate.attempts),
                "attempted_artifacts": list(fault_gate.attempts),
            },
            config_integrity=config_integrity,
            runtime_overrides=overlay.overrides,
            checks=checks,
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
                "temporary_config": "memory_only",
            },
            elapsed_ms=elapsed_ms,
        )

    @staticmethod
    def _validate_policy(
        config: Any,
        settings: RealBackendFailoverDrillSettings,
    ) -> ProductionBackendPolicySettings:
        policy_settings = ProductionBackendPolicySettings.from_config(config)
        if not policy_settings.enabled:
            raise RealBackendFailoverDrillError(
                "inference.backend_policy.enabled must be true"
            )
        if not policy_settings.enable_emergency_fallback:
            raise RealBackendFailoverDrillError(
                "inference.backend_policy.enable_emergency_fallback must be true"
            )

        production = [
            candidate
            for candidate in policy_settings.candidates
            if candidate.enabled
            and candidate.admission == "production"
            and candidate.acceptance == "passed"
        ]
        if not production:
            raise RealBackendFailoverDrillError(
                "no enabled and accepted production candidate is configured"
            )
        emergency = [
            candidate
            for candidate in policy_settings.candidates
            if candidate.enabled
            and candidate.admission == "emergency"
            and candidate.acceptance == "passed"
            and candidate.backend == settings.emergency_backend
        ]
        if not emergency:
            raise RealBackendFailoverDrillError(
                "no enabled and accepted emergency candidate matches "
                f"{settings.emergency_backend}"
            )

        reports = ProductionBackendPolicy.from_config(config).inspect()
        if not any(
            report.status == "ready" and report.candidate in production
            for report in reports
        ):
            raise RealBackendFailoverDrillError(
                "no production candidate is ready for the baseline phase"
            )
        first_ready_emergency = next(
            (
                report.candidate
                for report in reports
                if report.status == "ready_emergency"
            ),
            None,
        )
        if first_ready_emergency not in emergency:
            detail = (
                first_ready_emergency.backend
                if first_ready_emergency is not None
                else "none"
            )
            raise RealBackendFailoverDrillError(
                "the first ready emergency candidate must match "
                f"{settings.emergency_backend}; got {detail}"
            )
        return policy_settings

    def _probe(
        self,
        engine: InferenceEngine,
        image: Path,
        *,
        phase: str,
    ) -> RealBackendInferenceProbe:
        started_at = self._monotonic()
        result = engine.predict(
            source=str(image),
            save=False,
            stream=False,
            verbose=False,
        )
        elapsed_ms = round((self._monotonic() - started_at) * 1000.0, 3)
        status = build_backend_runtime_status(engine)
        detections = getattr(result, "detections", ()) or ()
        return RealBackendInferenceProbe(
            phase=phase,
            backend=str(status.get("backend") or ""),
            device=str(status.get("device") or ""),
            model_path=str(status.get("model_path") or ""),
            admission=str(status.get("admission") or ""),
            acceptance=str(status.get("acceptance") or ""),
            degraded=bool(status.get("degraded")),
            detection_count=len(detections),
            image_width=int(getattr(result, "width", 0) or 0),
            image_height=int(getattr(result, "height", 0) or 0),
            inference_time_ms=round(
                float(getattr(result, "inference_time_ms", 0.0) or 0.0),
                3,
            ),
            elapsed_ms=elapsed_ms,
            status=status,
        )

    def _wait_for_recovery(
        self,
        engine: InferenceEngine,
        settings: RealBackendFailoverDrillSettings,
    ) -> None:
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
                return
            self._sleep(settings.poll_interval_sec)
        recovery = last_status.get("recovery", {})
        raise RealBackendFailoverDrillError(
            "automatic production recovery timed out: "
            f"backend={last_status.get('backend')}, "
            f"admission={last_status.get('admission')}, "
            f"state={recovery.get('state')}, "
            f"error={recovery.get('last_error')}"
        )

    @staticmethod
    def _build_checks(
        *,
        settings: RealBackendFailoverDrillSettings,
        baseline: RealBackendInferenceProbe,
        degraded: RealBackendInferenceProbe,
        recovered: RealBackendInferenceProbe,
        degraded_attempts: tuple[dict[str, Any], ...],
        fault_attempts: tuple[str, ...],
        config_unchanged: bool,
        cleanup_errors: list[str],
    ) -> tuple[RealBackendFailoverDrillCheck, ...]:
        degraded_observability = degraded.status.get("observability", {})
        recovered_recovery = recovered.status.get("recovery", {})
        model_paths_transitioned = (
            baseline.model_path != degraded.model_path
            and degraded.model_path != recovered.model_path
        )
        production_load_failures = [
            attempt
            for attempt in degraded_attempts
            if attempt.get("admission") == "production"
            and attempt.get("status") == "load_failed"
        ]
        return (
            RealBackendFailoverDrillCheck(
                name="baseline_production_inference",
                passed=(
                    baseline.admission == "production"
                    and baseline.acceptance == "passed"
                    and baseline.degraded is False
                    and baseline.image_width > 0
                    and baseline.image_height > 0
                ),
                detail=(
                    f"backend={baseline.backend}, device={baseline.device}, "
                    f"detections={baseline.detection_count}"
                ),
            ),
            RealBackendFailoverDrillCheck(
                name="production_fault_injection",
                passed=bool(fault_attempts and production_load_failures),
                detail=(
                    f"injected_attempts={len(fault_attempts)}, "
                    f"load_failed={len(production_load_failures)}"
                ),
            ),
            RealBackendFailoverDrillCheck(
                name="accepted_emergency_selected",
                passed=(
                    degraded.backend == settings.emergency_backend
                    and degraded.admission == "emergency"
                    and degraded.acceptance == "passed"
                    and degraded.degraded is True
                ),
                detail=(
                    f"backend={degraded.backend}, admission={degraded.admission}, "
                    f"acceptance={degraded.acceptance}"
                ),
            ),
            RealBackendFailoverDrillCheck(
                name="degraded_inference_available",
                passed=degraded.image_width > 0 and degraded.image_height > 0,
                detail=(
                    f"detections={degraded.detection_count}, "
                    f"elapsed_ms={degraded.elapsed_ms}"
                ),
            ),
            RealBackendFailoverDrillCheck(
                name="degradation_warning_emitted_locally",
                passed=(
                    degraded_observability.get("state") == "degraded"
                    and degraded_observability.get("alert_emitted_count_total", 0) >= 1
                    and degraded_observability.get("notifications_enabled") is False
                ),
                detail=(
                    "state="
                    f"{degraded_observability.get('state')}, "
                    "alerts="
                    f"{degraded_observability.get('alert_emitted_count_total')}, "
                    "external_notifications="
                    f"{degraded_observability.get('notifications_enabled')}"
                ),
            ),
            RealBackendFailoverDrillCheck(
                name="automatic_production_recovery",
                passed=(
                    recovered.admission == "production"
                    and recovered.acceptance == "passed"
                    and recovered.degraded is False
                    and recovered_recovery.get("state") == "recovered"
                    and recovered_recovery.get("attempt_count", 0) >= 1
                ),
                detail=(
                    f"backend={recovered.backend}, "
                    f"state={recovered_recovery.get('state')}, "
                    f"attempts={recovered_recovery.get('attempt_count')}"
                ),
            ),
            RealBackendFailoverDrillCheck(
                name="recovered_inference_available",
                passed=recovered.image_width > 0 and recovered.image_height > 0,
                detail=(
                    f"detections={recovered.detection_count}, "
                    f"elapsed_ms={recovered.elapsed_ms}"
                ),
            ),
            RealBackendFailoverDrillCheck(
                name="real_model_transition",
                passed=model_paths_transitioned,
                detail=(
                    f"{baseline.model_path} -> {degraded.model_path} -> "
                    f"{recovered.model_path}"
                ),
            ),
            RealBackendFailoverDrillCheck(
                name="formal_config_unchanged",
                passed=config_unchanged,
                detail=f"source config checksum unchanged={config_unchanged}",
            ),
            RealBackendFailoverDrillCheck(
                name="resource_cleanup",
                passed=not cleanup_errors,
                detail="ok" if not cleanup_errors else "; ".join(cleanup_errors),
            ),
        )


def _selection_attempts(
    engine: InferenceEngine,
) -> tuple[dict[str, Any], ...]:
    selection = engine.backend_policy_status
    if selection is None:
        return ()
    return tuple(
        {
            "backend": attempt.candidate.backend,
            "device": attempt.candidate.device,
            "artifact": str(attempt.candidate.artifact),
            "admission": attempt.candidate.admission,
            "acceptance": attempt.candidate.acceptance,
            "status": attempt.status,
            "detail": attempt.detail,
        }
        for attempt in selection.attempts
    )


def _config_fingerprint(config: Any) -> dict[str, Any]:
    path: Path | None = None
    for attribute in CONFIG_PATH_ATTRS:
        value = getattr(config, attribute, None)
        if not value or callable(value):
            continue
        candidate = Path(value).expanduser().resolve()
        if candidate.is_file():
            path = candidate
            break
    if path is None:
        return {
            "verified": False,
            "path": "",
            "sha256": "",
            "size_bytes": 0,
        }
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "verified": True,
        "path": str(path),
        "sha256": digest,
        "size_bytes": path.stat().st_size,
    }


# Public shared runtime primitives for longer real-model exercises.  The
# underscore-prefixed names remain intact for backward compatibility.
ProductionFaultGate = _ProductionFaultGate
FaultInjectingInferenceEngine = _FaultInjectingInferenceEngine
selection_attempts = _selection_attempts
config_fingerprint = _config_fingerprint
validate_real_failover_policy = RealBackendFailoverDrillRunner._validate_policy


def run_real_backend_failover_drill(
    config: Any,
    *,
    logger: logging.Logger | None = None,
) -> RealBackendFailoverDrillReport:
    """Run a local-only real-model failover and recovery scenario."""

    return RealBackendFailoverDrillRunner(config, logger=logger).run()


__all__ = [
    "EngineFactory",
    "FaultInjectingInferenceEngine",
    "ProductionFaultGate",
    "RealBackendFailoverDrillCheck",
    "RealBackendFailoverDrillError",
    "RealBackendFailoverDrillReport",
    "RealBackendFailoverDrillRunner",
    "RealBackendInferenceProbe",
    "config_fingerprint",
    "run_real_backend_failover_drill",
    "selection_attempts",
    "validate_real_failover_policy",
]
