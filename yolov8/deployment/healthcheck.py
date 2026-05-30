#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生产级健康探针服务 (healthcheck.py)
由部署智能体维护 — 严禁引入模型推理或训练逻辑

提供两个标准 Kubernetes/Docker 探针端点：
  - GET /healthz   → Liveness Probe：服务进程是否存活
  - GET /readyz    → Readiness Probe：服务是否准备好接受流量（模型已加载、显存正常）
  - GET /metrics   → 轻量的 Prometheus 格式监控指标

可作为独立 FastAPI 路由集成到主 API 服务器，也可独立运行。

集成方式（推荐）：
    from yolov8.deployment.healthcheck import health_router
    app.include_router(health_router)
"""

from __future__ import annotations

import logging
import time
import math
from typing import Any, Dict

logger = logging.getLogger(__name__)


def _bounded_float(value: Any, default: float, minimum: float, maximum: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    return max(minimum, min(maximum, number))


def _non_negative_int(value: Any, default: int = 0) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return max(0, number)

# ---------------------------------------------------------------------------
# 核心健康检查逻辑（与框架解耦，可独立测试）
# ---------------------------------------------------------------------------

class HealthInspector:
    """
    运行时健康状态检查器。

    检查项目：
      - GPU 显存可用性（有显卡时）
      - 系统内存使用率
      - ModelService 中活跃模型槽位数量
    """

    def __init__(self, cfg: Any = None) -> None:
        self._cfg = cfg
        self._start_time: float = time.time()

    def liveness(self) -> Dict[str, Any]:
        """
        Liveness 探针：服务进程是否存活。
        只要能回应就是存活，无需深度检查。
        """
        return {
            "status": "alive",
            "uptime_sec": round(time.time() - self._start_time, 1),
        }

    def readiness(self) -> Dict[str, Any]:
        """
        Readiness 探针：服务是否就绪可接受请求。
        会检查模型是否已加载、内存是否正常。
        """
        checks: Dict[str, Any] = {}
        all_pass = True

        # 检查 1：GPU 显存
        gpu_info = self._check_gpu()
        checks["gpu"] = gpu_info
        if not gpu_info.get("ok", True):
            all_pass = False

        # 检查 2：系统内存
        mem_info = self._check_memory()
        checks["memory"] = mem_info
        if not mem_info.get("ok", True):
            all_pass = False

        # 检查 3：ModelService 模型槽位
        model_info = self._check_model_service()
        checks["model_service"] = model_info
        if model_info.get("ready_slots", 0) <= 0:
            all_pass = False

        return {
            "status": "ready" if all_pass else "degraded",
            "checks": checks,
            "uptime_sec": round(time.time() - self._start_time, 1),
        }

    def metrics(self) -> str:
        """
        返回 Prometheus 格式的轻量监控指标文本。
        """
        lines = []
        uptime = round(time.time() - self._start_time, 1)
        lines.append(f"# HELP yolov8_uptime_seconds Service uptime in seconds")
        lines.append(f"# TYPE yolov8_uptime_seconds gauge")
        lines.append(f"yolov8_uptime_seconds {uptime}")

        gpu = self._check_gpu()
        if "available_gb" in gpu:
            lines.append(f"# HELP yolov8_gpu_memory_available_gb Available GPU memory in GB")
            lines.append(f"# TYPE yolov8_gpu_memory_available_gb gauge")
            lines.append(f"yolov8_gpu_memory_available_gb {gpu['available_gb']:.2f}")

        mem = self._check_memory()
        if "used_pct" in mem:
            lines.append(f"# HELP yolov8_memory_used_percent System memory usage percent")
            lines.append(f"# TYPE yolov8_memory_used_percent gauge")
            lines.append(f"yolov8_memory_used_percent {mem['used_pct']:.1f}")

        model = self._check_model_service()
        lines.append(f"# HELP yolov8_model_slots_ready Number of ready model slots")
        lines.append(f"# TYPE yolov8_model_slots_ready gauge")
        lines.append(f"yolov8_model_slots_ready {model.get('ready_slots', 0)}")

        return "\n".join(lines) + "\n"

    # ------------------------------------------------------------------
    # 私有检查逻辑
    # ------------------------------------------------------------------

    def _check_gpu(self) -> Dict[str, Any]:
        try:
            import torch
            if not torch.cuda.is_available():
                return {"ok": True, "device": "cpu", "note": "No GPU, running on CPU"}
            free, total = torch.cuda.mem_get_info(0)
            free_gb = free / (1024 ** 3)
            total_gb = total / (1024 ** 3)
            used_pct = (1 - free / total) * 100

            oom_threshold = 1.0
            if self._cfg:
                try:
                    oom_threshold = _bounded_float(
                        self._cfg.get("api.oom_memory_threshold_gb", 1.0),
                        1.0,
                        0.0,
                        float("inf"),
                    )
                except Exception:
                    oom_threshold = 1.0

            ok = free_gb >= oom_threshold
            return {
                "ok": ok,
                "device": torch.cuda.get_device_name(0),
                "available_gb": round(free_gb, 2),
                "total_gb": round(total_gb, 2),
                "used_pct": round(used_pct, 1),
                "warning": None if ok else f"可用显存 {free_gb:.1f}GB 低于阈值 {oom_threshold}GB",
            }
        except Exception as exc:
            return {"ok": True, "note": f"GPU 检查跳过: {exc}"}

    def _check_memory(self) -> Dict[str, Any]:
        try:
            import psutil
            vm = psutil.virtual_memory()
            used_pct = vm.percent
            threshold_pct = 90.0
            if self._cfg:
                try:
                    threshold_pct = _bounded_float(
                        self._cfg.get("api.memory_usage_threshold_pct", 90.0),
                        90.0,
                        0.0,
                        100.0,
                    )
                except Exception:
                    threshold_pct = 90.0
            ok = used_pct < threshold_pct
            return {
                "ok": ok,
                "used_pct": round(used_pct, 1),
                "available_gb": round(vm.available / (1024 ** 3), 2),
                "threshold_pct": round(threshold_pct, 1),
                "warning": None if ok else f"系统内存使用率 {used_pct:.0f}% 过高",
            }
        except ImportError:
            return {"ok": True, "note": "psutil 未安装，跳过内存检查"}
        except Exception as exc:
            return {"ok": True, "note": f"Memory 检查跳过: {exc}"}

    def _check_model_service(self) -> Dict[str, Any]:
        try:
            from yolov8.utils.model.model_service import ModelService
            svc = ModelService.get_instance()
            status = svc.status()
            if not isinstance(status, dict):
                return {
                    "total_slots": 0,
                    "ready_slots": 0,
                    "note": "ModelService status is not a dictionary",
                }
            slots = status.get("slots", {})
            if not isinstance(slots, dict):
                slots = {}
            ready = sum(
                1 for s in slots.values()
                if isinstance(s, dict) and s.get("state") == "ready"
            )
            return {
                "total_slots": _non_negative_int(
                    status.get("registered_slots"),
                    len(slots),
                ),
                "ready_slots": ready,
            }
        except Exception:
            return {"total_slots": 0, "ready_slots": 0, "note": "ModelService 未初始化"}


# ---------------------------------------------------------------------------
# FastAPI 路由（将健康检查集成到主 API 服务器）
# ---------------------------------------------------------------------------

def build_health_router(cfg: Any = None):
    """
    构建并返回 FastAPI 健康检查路由器。

    用法::

        from fastapi import FastAPI
        from yolov8.deployment.healthcheck import build_health_router

        app = FastAPI()
        app.include_router(build_health_router())
    """
    try:
        from fastapi import APIRouter
        from fastapi.responses import PlainTextResponse, JSONResponse
    except ImportError:
        raise ImportError("请先安装 FastAPI: pip install fastapi")

    router = APIRouter(tags=["Health"])
    inspector = HealthInspector(cfg=cfg)

    @router.get("/healthz", summary="Liveness 探针")
    def healthz():
        """Docker HEALTHCHECK 和 K8s Liveness Probe 用此端点。"""
        return JSONResponse(content=inspector.liveness())

    @router.get("/readyz", summary="Readiness 探针")
    def readyz():
        """K8s Readiness Probe 用此端点，判断 Pod 是否准备好接收流量。"""
        result = inspector.readiness()
        status_code = 200 if result["status"] == "ready" else 503
        return JSONResponse(content=result, status_code=status_code)

    @router.get("/metrics", summary="Prometheus 格式监控指标", response_class=PlainTextResponse)
    def metrics():
        """供 Prometheus 定时抓取的轻量指标端点。"""
        return PlainTextResponse(content=inspector.metrics(), media_type="text/plain")

    return router


# 向后兼容别名
health_router = None
try:
    health_router = build_health_router()
except ImportError:
    pass  # FastAPI 未安装时，health_router 为 None，import 不报错


__all__ = [
    "HealthInspector",
    "build_health_router",
    "health_router",
]
