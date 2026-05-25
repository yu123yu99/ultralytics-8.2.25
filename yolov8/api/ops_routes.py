#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Operational routes for training, system status, and result export."""

from yolov8.api.response_models import ExportResultsResponse, SystemStatusResponse, TrainingStatusResponse
from yolov8.api.route_utils import build_error_responses, log_and_raise_http_error, success_response


def register_ops_routes(app, deps) -> None:
    @app.get(
        "/api/v1/training/status",
        response_model=TrainingStatusResponse,
        responses=build_error_responses(500),
    )
    async def get_training_status():
        try:
            from yolov8.core.train import get_training_statistics

            stats = get_training_statistics()
            return success_response(statistics=stats)
        except Exception as exc:
            log_and_raise_http_error(deps.logger, "获取训练状态失败", exc)

    @app.get(
        "/api/v1/system/status",
        response_model=SystemStatusResponse,
        responses=build_error_responses(500),
    )
    async def get_system_status():
        try:
            import psutil

            cpu_percent = psutil.cpu_percent(interval=1)
            memory = psutil.virtual_memory()
            disk = psutil.disk_usage("/")

            gpu_info = {}
            try:
                import torch

                if torch.cuda.is_available():
                    gpu_info = {
                        "available": True,
                        "count": torch.cuda.device_count(),
                        "current_device": torch.cuda.current_device(),
                    }
            except Exception as exc:
                deps.logger.debug("获取 GPU 信息失败: %s", exc)
                gpu_info = {"available": False}

            return success_response(
                cpu_percent=cpu_percent,
                memory_percent=memory.percent,
                disk_percent=disk.percent,
                gpu=gpu_info,
            )
        except Exception as exc:
            log_and_raise_http_error(deps.logger, "获取系统状态失败", exc)

    @app.post(
        "/api/v1/export/results",
        response_model=ExportResultsResponse,
        responses=build_error_responses(400, 500),
    )
    async def export_detection_results(request: dict):
        try:
            from yolov8.core.predict import export_results

            output_path = export_results(
                results=request.get("results", []),
                model_path=request.get("model_path", ""),
                source=request.get("source", ""),
                export_format=request.get("format", "json"),
                config=deps.get_config(),
                logger=deps.logger,
                path_helper=deps.path_helper,
            )
            return success_response(output_path=str(output_path) if output_path else None)
        except Exception as exc:
            log_and_raise_http_error(deps.logger, "导出检测结果失败", exc)
