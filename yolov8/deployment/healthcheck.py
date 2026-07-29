#!/usr/bin/env python3
"""Framework-neutral liveness, readiness, and Prometheus health probes."""

from __future__ import annotations

import logging
import math
import time
from typing import Any, Dict

from yolov8.deployment.healthcheck_config import (
    HealthCheckConfig,
    resolve_healthcheck_config,
)
from yolov8.utils.common.env_config import config as _global_cfg

logger = logging.getLogger(__name__)


def _non_negative_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    if number < 0 or isinstance(value, float) and not value.is_integer():
        return default
    return number


def _finite_metric(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


class HealthInspector:
    """Collect lightweight runtime health without executing model inference."""

    def __init__(self, cfg: Any = None) -> None:
        self._cfg = cfg if cfg is not None else _global_cfg
        self._settings: HealthCheckConfig = resolve_healthcheck_config(self._cfg)
        self._started_at = time.monotonic()

    def liveness(self) -> Dict[str, Any]:
        """Report whether the process can respond."""
        return {
            "status": "alive",
            "uptime_sec": self._uptime_sec(),
        }

    def readiness(self) -> Dict[str, Any]:
        """Report whether runtime resources are ready to accept traffic."""
        gpu_info = self._check_gpu()
        memory_info = self._check_memory()
        model_info = self._check_model_service()
        model_ready = (
            model_info.get("ready_slots", 0) > 0
            or not self._settings.require_ready_model
        )
        ready = bool(
            gpu_info.get("ok", False)
            and memory_info.get("ok", False)
            and model_ready
        )
        return {
            "status": "ready" if ready else "degraded",
            "checks": {
                "gpu": gpu_info,
                "memory": memory_info,
                "model_service": model_info,
            },
            "uptime_sec": self._uptime_sec(),
        }

    def metrics(self) -> str:
        """Return metrics in the Prometheus text exposition format."""
        lines = [
            "# HELP yolov8_uptime_seconds Service uptime in seconds",
            "# TYPE yolov8_uptime_seconds gauge",
            f"yolov8_uptime_seconds {self._uptime_sec()}",
        ]

        gpu = self._check_gpu()
        self._append_health_metric(lines, "gpu", bool(gpu.get("ok", False)))
        gpu_available = _finite_metric(gpu.get("available_gb"))
        if gpu_available is not None:
            lines.extend(
                [
                    "# HELP yolov8_gpu_memory_available_gb Available GPU memory in GB",
                    "# TYPE yolov8_gpu_memory_available_gb gauge",
                    f"yolov8_gpu_memory_available_gb {gpu_available:.2f}",
                ]
            )

        memory = self._check_memory()
        self._append_health_metric(lines, "memory", bool(memory.get("ok", False)))
        memory_used = _finite_metric(memory.get("used_pct"))
        if memory_used is not None:
            lines.extend(
                [
                    "# HELP yolov8_memory_used_percent System memory usage percent",
                    "# TYPE yolov8_memory_used_percent gauge",
                    f"yolov8_memory_used_percent {memory_used:.1f}",
                ]
            )

        model = self._check_model_service()
        total_slots = _non_negative_int(model.get("total_slots"), 0)
        ready_slots = _non_negative_int(model.get("ready_slots"), 0)
        lines.extend(
            [
                "# HELP yolov8_model_slots_total Number of registered model slots",
                "# TYPE yolov8_model_slots_total gauge",
                f"yolov8_model_slots_total {total_slots}",
                "# HELP yolov8_model_slots_ready Number of ready model slots",
                "# TYPE yolov8_model_slots_ready gauge",
                f"yolov8_model_slots_ready {ready_slots}",
            ]
        )
        return "\n".join(lines) + "\n"

    def _uptime_sec(self) -> float:
        return round(max(0.0, time.monotonic() - self._started_at), 1)

    @staticmethod
    def _append_health_metric(lines: list[str], resource: str, ok: bool) -> None:
        metric = f"yolov8_{resource}_health"
        lines.extend(
            [
                f"# HELP {metric} Whether the {resource} health check passes",
                f"# TYPE {metric} gauge",
                f"{metric} {1 if ok else 0}",
            ]
        )

    def _check_gpu(self) -> Dict[str, Any]:
        try:
            import torch

            if not torch.cuda.is_available():
                return {
                    "ok": True,
                    "device": "cpu",
                    "note": "CUDA is unavailable; GPU memory check is not required",
                }

            index = self._settings.gpu_device_index
            free, total = torch.cuda.mem_get_info(index)
            free_gb = float(free) / (1024**3)
            total_gb = float(total) / (1024**3)
            if (
                not math.isfinite(free_gb)
                or not math.isfinite(total_gb)
                or total_gb <= 0
                or free_gb < 0
                or free_gb > total_gb
            ):
                raise ValueError("CUDA returned invalid memory statistics")

            threshold = self._settings.gpu_memory_threshold_gb
            ok = free_gb >= threshold
            return {
                "ok": ok,
                "device": str(torch.cuda.get_device_name(index)),
                "device_index": index,
                "available_gb": round(free_gb, 2),
                "total_gb": round(total_gb, 2),
                "used_pct": round((1.0 - free_gb / total_gb) * 100.0, 1),
                "threshold_gb": threshold,
                "warning": (
                    None
                    if ok
                    else f"Available GPU memory {free_gb:.1f}GB is below {threshold}GB"
                ),
            }
        except Exception as exc:
            logger.warning("GPU health check failed: %s", exc)
            return {
                "ok": False,
                "note": f"GPU health check failed: {type(exc).__name__}: {exc}",
            }

    def _check_memory(self) -> Dict[str, Any]:
        try:
            import psutil

            memory = psutil.virtual_memory()
            used_pct = float(memory.percent)
            available_gb = float(memory.available) / (1024**3)
            if (
                not math.isfinite(used_pct)
                or not 0.0 <= used_pct <= 100.0
                or not math.isfinite(available_gb)
                or available_gb < 0.0
            ):
                raise ValueError("psutil returned invalid memory statistics")

            threshold = self._settings.memory_usage_threshold_pct
            ok = used_pct < threshold
            return {
                "ok": ok,
                "used_pct": round(used_pct, 1),
                "available_gb": round(available_gb, 2),
                "threshold_pct": threshold,
                "warning": (
                    None
                    if ok
                    else f"System memory usage {used_pct:.0f}% reached {threshold}%"
                ),
            }
        except Exception as exc:
            logger.warning("System memory health check failed: %s", exc)
            return {
                "ok": False,
                "note": f"Memory health check failed: {type(exc).__name__}: {exc}",
            }

    @staticmethod
    def _check_model_service() -> Dict[str, Any]:
        try:
            from yolov8.utils.model.model_service import ModelService

            existing_getter = getattr(ModelService, "get_existing_instance", None)
            service = (
                existing_getter()
                if callable(existing_getter)
                else ModelService.get_instance()
            )
            if service is None:
                return {
                    "total_slots": 0,
                    "ready_slots": 0,
                    "note": "ModelService is not initialized",
                }

            status = service.status()
            if not isinstance(status, dict):
                return {
                    "total_slots": 0,
                    "ready_slots": 0,
                    "note": "ModelService status is not a dictionary",
                }
            slots = status.get("slots", {})
            if not isinstance(slots, dict):
                slots = {}
            ready_slots = sum(
                1
                for slot in slots.values()
                if isinstance(slot, dict) and slot.get("state") == "ready"
            )
            total_slots = max(
                len(slots),
                _non_negative_int(status.get("registered_slots"), len(slots)),
            )
            return {
                "total_slots": total_slots,
                "ready_slots": ready_slots,
            }
        except Exception as exc:
            logger.warning("ModelService health check failed: %s", exc)
            return {
                "total_slots": 0,
                "ready_slots": 0,
                "note": f"ModelService unavailable: {type(exc).__name__}: {exc}",
            }


def build_health_router(cfg: Any = None):
    """Build a FastAPI router for liveness, readiness, and metrics."""
    try:
        from fastapi import APIRouter
        from fastapi.responses import JSONResponse, PlainTextResponse
    except ImportError as exc:
        raise ImportError("FastAPI is required for deployment health routes") from exc

    router = APIRouter(tags=["Health"])
    inspector = HealthInspector(cfg=cfg)

    @router.get("/healthz", summary="Liveness probe")
    def healthz():
        return JSONResponse(content=inspector.liveness())

    @router.get("/readyz", summary="Readiness probe")
    def readyz():
        result = inspector.readiness()
        status_code = 200 if result["status"] == "ready" else 503
        return JSONResponse(content=result, status_code=status_code)

    @router.get(
        "/metrics",
        summary="Prometheus metrics",
        response_class=PlainTextResponse,
    )
    def metrics():
        return PlainTextResponse(
            content=inspector.metrics(),
            media_type="text/plain; version=0.0.4",
        )

    return router


health_router = None
try:
    health_router = build_health_router()
except ImportError:
    pass


__all__ = [
    "HealthInspector",
    "build_health_router",
    "health_router",
]
