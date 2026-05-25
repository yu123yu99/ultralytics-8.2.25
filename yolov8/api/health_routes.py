#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Health and root routes for the local API server."""

from datetime import datetime

from yolov8.api.response_models import HealthResponse, RootResponse


def register_health_routes(app, deps) -> None:
    @app.get("/", response_model=RootResponse)
    async def root():
        return {
            "message": "YOLOv8 Local API Server",
            "version": "1.0.0",
            "status": "running",
            "endpoints": {
                "health": "/health",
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
            deps.logger.debug("GPU 信息获取失败（非致命）: %s", exc)

        api_middleware = deps.get_api_middleware()
        return {
            "status": "healthy",
            "timestamp": datetime.now().isoformat(),
            "cached_models": deps.runtime.cached_model_paths(),
            "auth_enabled": api_middleware.auth_enabled if api_middleware else False,
            "rate_limit_enabled": api_middleware.rate_limit_enabled if api_middleware else False,
            "gpu_available": gpu_available,
            "vram_free_gb": vram_free_gb,
        }

    @app.get("/healthz", response_model=HealthResponse)
    async def health_check_compat():
        return await health_check()
