"""Read-only API endpoint for inference-backend observability metrics."""

from __future__ import annotations

from datetime import datetime, timezone

from yolov8.api.response_models import InferenceBackendMetricsResponse
from yolov8.core.inference.backend_metrics import build_backend_metrics_summary


def _safe_backend_statuses(deps) -> list[dict]:
    try:
        runtime = getattr(deps, "runtime", None)
        statuses = runtime.cached_backend_statuses() if runtime is not None else []
    except Exception as exc:
        logger = getattr(deps, "logger", None)
        if logger is not None:
            logger.warning(
                "Inference backend metrics snapshot unavailable: %s",
                exc,
            )
        return []
    if isinstance(statuses, (str, bytes)) or not isinstance(
        statuses,
        (list, tuple),
    ):
        return []
    return [dict(item) for item in statuses if isinstance(item, dict)]


def register_backend_metrics_routes(app, deps) -> None:
    @app.get(
        "/api/v1/inference/backend/metrics",
        response_model=InferenceBackendMetricsResponse,
    )
    async def inference_backend_metrics():
        statuses = _safe_backend_statuses(deps)
        return {
            "success": True,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "summary": build_backend_metrics_summary(statuses),
            "engines": statuses,
        }


__all__ = ["register_backend_metrics_routes"]
