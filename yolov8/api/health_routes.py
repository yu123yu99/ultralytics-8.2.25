#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Health and root routes for the local API server."""

from datetime import datetime

from yolov8.api.response_models import HealthResponse, RootResponse
from yolov8.version import __version__


def _log_debug(deps, message: str, *args) -> None:
    logger = getattr(deps, "logger", None)
    if logger is None or not hasattr(logger, "debug"):
        return
    try:
        logger.debug(message, *args)
    except Exception:
        return


def _safe_api_middleware(deps):
    try:
        return deps.get_api_middleware()
    except Exception as exc:
        _log_debug(deps, "API middleware unavailable during health check: %s", exc)
        return None


def _safe_cached_models(deps) -> list[str]:
    try:
        runtime = getattr(deps, "runtime", None)
        cached = runtime.cached_model_paths() if runtime is not None else []
    except Exception as exc:
        _log_debug(deps, "Model cache unavailable during health check: %s", exc)
        return []
    if isinstance(cached, (str, bytes)) or not isinstance(cached, (list, tuple, set)):
        return []
    return [str(item) for item in cached if str(item).strip()]


def _safe_backend_statuses(deps) -> list[dict]:
    try:
        runtime = getattr(deps, "runtime", None)
        statuses = (
            runtime.cached_backend_statuses()
            if runtime is not None
            else []
        )
    except Exception as exc:
        _log_debug(
            deps,
            "Backend status unavailable during health check: %s",
            exc,
        )
        return []
    if isinstance(statuses, (str, bytes)) or not isinstance(
        statuses,
        (list, tuple),
    ):
        return []
    return [dict(item) for item in statuses if isinstance(item, dict)]


def _safe_bool_attr(obj, attr_name: str) -> bool:
    try:
        return bool(getattr(obj, attr_name, False)) if obj is not None else False
    except Exception:
        return False


def register_health_routes(app, deps) -> None:
    @app.get("/", response_model=RootResponse)
    async def root():
        return {
            "message": "YOLOv8 Local API Server",
            "version": __version__,
            "status": "running",
            "endpoints": {
                "health": "/health",
                "backend_metrics": "/api/v1/inference/backend/metrics",
                "models": "/api/v1/models",
                "detect_image": "/api/v1/detect/image",
                "detect_video": "/api/v1/detect/video",
                "model_info": "/api/v1/models/{model_path}/info",
            },
        }

    @app.get("/health", response_model=HealthResponse)
    async def health_check():
        vram_free_gb = 0.0
        gpu_available = False
        try:
            import torch

            if torch.cuda.is_available():
                gpu_available = True
                vram_free_gb = round(torch.cuda.mem_get_info()[0] / (1024**3), 2)
        except Exception as exc:
            _log_debug(deps, "GPU 信息获取失败（非致命）: %s", exc)

        api_middleware = _safe_api_middleware(deps)
        backend_statuses = _safe_backend_statuses(deps)
        inference_degraded = any(
            bool(item.get("degraded")) for item in backend_statuses
        )
        return {
            "status": "degraded" if inference_degraded else "healthy",
            "timestamp": datetime.now().isoformat(),
            "cached_models": _safe_cached_models(deps),
            "backend_statuses": backend_statuses,
            "inference_degraded": inference_degraded,
            "auth_enabled": _safe_bool_attr(api_middleware, "auth_enabled"),
            "rate_limit_enabled": _safe_bool_attr(
                api_middleware,
                "rate_limit_enabled",
            ),
            "gpu_available": gpu_available,
            "vram_free_gb": vram_free_gb,
        }

    @app.get("/healthz", response_model=HealthResponse)
    async def health_check_compat():
        return await health_check()
