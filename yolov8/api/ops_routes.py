#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Operational routes for training, system status, and result export."""

from __future__ import annotations

from typing import Any

from fastapi import HTTPException

from yolov8.api.response_models import ExportResultsResponse, SystemStatusResponse, TrainingStatusResponse
from yolov8.api.route_utils import build_error_responses, log_and_raise_http_error, success_response


_DEFAULT_RESULT_EXPORT_FORMATS = ("json", "csv", "excel", "xml", "yolo")
_DEFAULT_SYSTEM_STATUS_CPU_INTERVAL_SEC = 0.0
_DEFAULT_SYSTEM_STATUS_DISK_PATH = "."


def _config_get(config: Any, key: str, default: Any) -> Any:
    if config is None or not hasattr(config, "get"):
        return default
    return config.get(key, default)


def _allowed_result_export_formats(config: Any) -> set[str]:
    value = _config_get(
        config,
        "api.allowed_result_export_formats",
        list(_DEFAULT_RESULT_EXPORT_FORMATS),
    )

    if isinstance(value, str):
        values = value.split(",")
    else:
        try:
            values = list(value)
        except TypeError:
            values = list(_DEFAULT_RESULT_EXPORT_FORMATS)

    allowed = {str(item).strip().lower().lstrip(".") for item in values if str(item).strip()}
    return allowed or set(_DEFAULT_RESULT_EXPORT_FORMATS)


def _validate_optional_text_field(request: dict[str, Any], key: str) -> str:
    value = request.get(key, "")
    if value is None:
        return ""
    if not isinstance(value, str):
        raise HTTPException(status_code=400, detail=f"{key} must be a string")
    return value


def _validate_result_export_request(request: dict[str, Any], config: Any) -> dict[str, Any]:
    if not isinstance(request, dict):
        raise HTTPException(status_code=400, detail="request body must be a JSON object")

    results = request.get("results", [])
    if not isinstance(results, list):
        raise HTTPException(status_code=400, detail="results must be a list")

    export_format = str(request.get("format", "json")).strip().lower().lstrip(".")
    if not export_format:
        raise HTTPException(status_code=400, detail="format must not be empty")

    allowed_formats = _allowed_result_export_formats(config)
    if export_format not in allowed_formats:
        allowed_text = ", ".join(sorted(allowed_formats))
        raise HTTPException(
            status_code=400,
            detail=f"unsupported export format '{export_format}', allowed formats: {allowed_text}",
        )

    return {
        "results": results,
        "model_path": _validate_optional_text_field(request, "model_path"),
        "source": _validate_optional_text_field(request, "source"),
        "format": export_format,
    }


def _export_output_path(export_result: Any) -> str | None:
    if export_result is True:
        return None
    if not export_result:
        raise HTTPException(status_code=500, detail="result export failed")
    return str(export_result)


def _system_status_cpu_interval_sec(config: Any) -> float:
    value = _config_get(
        config,
        "api.system_status_cpu_interval_sec",
        _DEFAULT_SYSTEM_STATUS_CPU_INTERVAL_SEC,
    )
    try:
        interval = float(value)
    except (TypeError, ValueError):
        return _DEFAULT_SYSTEM_STATUS_CPU_INTERVAL_SEC
    return max(0.0, interval)


def _system_status_disk_path(config: Any) -> str:
    configured_path = _config_get(config, "api.system_status_disk_path", None)
    if configured_path:
        return str(configured_path)
    return str(_config_get(config, "paths.root", _DEFAULT_SYSTEM_STATUS_DISK_PATH))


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
        except HTTPException:
            raise
        except Exception as exc:
            log_and_raise_http_error(deps.logger, "get training status failed", exc)

    @app.get(
        "/api/v1/system/status",
        response_model=SystemStatusResponse,
        responses=build_error_responses(500),
    )
    async def get_system_status():
        try:
            import psutil

            config = deps.get_config()
            cpu_percent = psutil.cpu_percent(interval=_system_status_cpu_interval_sec(config))
            memory = psutil.virtual_memory()
            disk = psutil.disk_usage(_system_status_disk_path(config))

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
                deps.logger.debug("get GPU info failed: %s", exc)
                gpu_info = {"available": False}

            return success_response(
                cpu_percent=cpu_percent,
                memory_percent=memory.percent,
                disk_percent=disk.percent,
                gpu=gpu_info,
            )
        except HTTPException:
            raise
        except Exception as exc:
            log_and_raise_http_error(deps.logger, "get system status failed", exc)

    @app.post(
        "/api/v1/export/results",
        response_model=ExportResultsResponse,
        responses=build_error_responses(400, 500),
    )
    async def export_detection_results(request: dict):
        try:
            from yolov8.core.predict import export_results

            config = deps.get_config()
            payload = _validate_result_export_request(request, config)
            export_result = export_results(
                results=payload["results"],
                model_path=payload["model_path"],
                source=payload["source"],
                export_format=payload["format"],
                config=config,
                logger=deps.logger,
                path_helper=deps.path_helper,
            )
            return success_response(output_path=_export_output_path(export_result))
        except HTTPException:
            raise
        except Exception as exc:
            log_and_raise_http_error(deps.logger, "export detection results failed", exc)

    @app.get(
        "/api/v1/self-healing/status",
        responses=build_error_responses(500),
    )
    async def get_self_healing_status():
        try:
            from yolov8.core.experimental.self_healing.self_healing import self_healing_manager
            
            with self_healing_manager._lock:
                heartbeats_info = {}
                for t_id, info in self_healing_manager.heartbeats.items():
                    heartbeats_info[t_id] = {
                        "last_heartbeat": info["timestamp"],
                        "metadata": info["metadata"]
                    }
                fused_list = list(self_healing_manager.fused_threads)
                restarts_history = {t_id: list(history) for t_id, history in self_healing_manager.restart_history.items()}

            return success_response(
                heartbeats=heartbeats_info,
                fused_threads=fused_list,
                restarts_history=restarts_history,
                total_recoveries=self_healing_manager.recovery_count
            )
        except Exception as exc:
            log_and_raise_http_error(deps.logger, "get self-healing status failed", exc)

    @app.post(
        "/api/v1/self-healing/reset",
        responses=build_error_responses(400, 500),
    )
    async def reset_self_healing_breaker(request: dict):
        try:
            thread_id = request.get("thread_id")
            if not thread_id:
                raise HTTPException(status_code=400, detail="thread_id must be provided")
            
            from yolov8.core.experimental.self_healing.self_healing import self_healing_manager
            self_healing_manager.reset_circuit_breaker(thread_id)
            return success_response(msg=f"Circuit breaker for thread {thread_id} reset successfully")
        except HTTPException:
            raise
        except Exception as exc:
            log_and_raise_http_error(deps.logger, "reset self-healing breaker failed", exc)

