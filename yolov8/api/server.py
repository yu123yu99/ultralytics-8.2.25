#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
本地REST API服务器
提供图像检测、视频检测、模型管理等API端点
无需联网，完全本地运行
"""

import sys
import os
from pathlib import Path
from types import SimpleNamespace

# 仅在脚本直接运行时补充工程根路径，避免全局污染
if __package__ is None:
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

import logging
import base64
import time
from typing import Optional, List, Dict, Any, TYPE_CHECKING
from datetime import datetime
import uvicorn

try:
    from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks, WebSocket, WebSocketDisconnect, Request
    from fastapi.responses import JSONResponse, StreamingResponse
    from starlette.middleware.cors import CORSMiddleware
    from fastapi import status
    from pydantic import BaseModel, Field
    from yolov8.utils.api.api_middleware import create_api_middleware
    from yolov8.utils.api_auth import AuthMethod
    FASTAPI_AVAILABLE = True
    WEBSOCKET_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False
    WEBSOCKET_AVAILABLE = False
    Request = None
    status = None
    # 兼容：在未安装 fastapi/pydantic 时允许导入本模块（仅用于类型/工具引用）
    BaseModel = object  # type: ignore
    def Field(*args, **kwargs):  # type: ignore
        return None

from yolov8.utils.common_init import init_common_modules
from yolov8.utils.inference_config import build_inference_params
from yolov8.api.detection_service import DetectionService
from yolov8.api.runtime import ApiRuntime

# FastAPI/Starlette 相关依赖在部分环境可能未安装：
# 将依赖性导入放到 FASTAPI_AVAILABLE 分支里，保证“仅导入模块”不会直接崩溃。
if FASTAPI_AVAILABLE:
    from yolov8.api.auth_routes import register_auth_routes
    from yolov8.api.error_handlers import register_error_handlers
    from yolov8.utils.api.api_middleware import create_api_middleware
    from yolov8.utils.api.api_auth import AuthMethod
    from yolov8.api.detection_routes import register_detection_routes
    from yolov8.api.health_routes import register_health_routes
    from yolov8.api.industrial_routes import register_industrial_routes
    from yolov8.api.model_routes import register_model_routes
    from yolov8.api.ops_routes import register_ops_routes
    from yolov8.api.stream_routes import register_stream_routes

# 注意：ultralytics/opencv/numpy/PIL 可能在“仅安装GUI/仅跑测试”的环境缺失。
# 这些依赖应在真正启动 API 或调用检测端点时再要求存在，避免 import 阶段直接崩溃。
if TYPE_CHECKING:
    from yolov8.core.inference.inference_engine import InferenceEngine as YOLOType  # pragma: no cover
else:
    YOLOType = object  # type: ignore

YOLO = None  # runtime YOLO class if available  # type: ignore
cv2 = None  # type: ignore
np = None  # type: ignore
Image = None  # type: ignore

_INFERENCE_DEPS_AVAILABLE = False
try:
    import cv2 as _cv2  # type: ignore
    import numpy as _np  # type: ignore
    from PIL import Image as _Image  # type: ignore

    cv2 = _cv2
    np = _np
    Image = _Image
    _INFERENCE_DEPS_AVAILABLE = True
except Exception:
    _INFERENCE_DEPS_AVAILABLE = False

# 初始化通用模块
config, logger, path_helper = init_common_modules()

# 全局状态占位符，将在模块末尾通过 create_app() 自动初始化
app = None
api_middleware = None
_api_runtime = None
_model_cache = None
_detection_service = None


def get_detect_semaphore():
    return _api_runtime.get_detect_semaphore() if _api_runtime else None


def _build_api_middleware(current_config):
    return _api_runtime.build_api_middleware(current_config) if _api_runtime else None


def _refresh_api_runtime(cfg=None, clear_model_cache: bool = False):
    global config, api_middleware
    if _api_runtime:
        _api_runtime.refresh(cfg, clear_model_cache=clear_model_cache)
        config = _api_runtime.config
        api_middleware = _api_runtime.api_middleware


class DetectionRequest(BaseModel):
    """检测请求模型"""
    model_path: Optional[str] = None
    conf_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    iou_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    image_size: Optional[int] = Field(default=640, ge=320, le=1920)


class DetectionResponse(BaseModel):
    """检测响应模型"""
    success: bool
    detections: List[Dict[str, Any]]
    processing_time: float
    model_path: str
    image_size: tuple


class ModelInfoResponse(BaseModel):
    """模型信息响应"""
    model_path: str
    model_size_mb: float
    classes: List[str]
    input_size: tuple
    device: str


def create_app(cfg=None) -> Optional[FastAPI]:
    """
    FastAPI 应用工厂函数（供测试和生产调用）。
    """
    global app, api_middleware, _api_runtime, _model_cache, _detection_service, config

    if not FASTAPI_AVAILABLE:
        raise ImportError("FastAPI 未安装，请运行: pip install fastapi uvicorn")

    # 1. 延迟防循环自调用递归
    if cfg is None:
        if app is not None:
            return app
        try:
            from yolov8.api.server import app as global_app
            if global_app is not None:
                return global_app
        except ImportError:
            pass
        
        # 否则，加载默认的 config
        from yolov8.utils.config import get_config
        cfg = get_config()

    # 2. 动态创建完全隔离的 FastAPI 实例
    local_app = FastAPI(
        title="YOLOv8 Local API",
        description="本地YOLOv8检测API服务器（无需联网）",
        version="1.0.0"
    )
    
    local_app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 3. 创建并刷新 ApiRuntime
    local_runtime = ApiRuntime(
        config=cfg,
        logger=logger,
        fastapi_available=FASTAPI_AVAILABLE,
        app=local_app,
        create_api_middleware=create_api_middleware if FASTAPI_AVAILABLE else None,
        auth_method_enum=AuthMethod if FASTAPI_AVAILABLE else None,
    )
    local_runtime.refresh(cfg, clear_model_cache=True)
    local_app.state.runtime = local_runtime

    # 4. 创建检测服务实例
    local_detection_service = DetectionService(
        runtime=local_runtime,
        logger=logger,
        http_exception_cls=HTTPException if FASTAPI_AVAILABLE else RuntimeError,
        inference_deps_available=_INFERENCE_DEPS_AVAILABLE,
        cv2_module=cv2,
        np_module=np,
    )

    # 5. 回填到模块级全局变量中（主要用于外界或测试以模块属性方式导入访问）
    if app is None:
        app = local_app
        api_middleware = local_runtime.api_middleware
        _api_runtime = local_runtime
        _model_cache = local_runtime.model_cache
        _detection_service = local_detection_service

    # 下方是依赖注入所需的局部函数封装
    def get_local_model(model_path: Optional[str] = None) -> "YOLOType":
        return local_detection_service.get_model(model_path)
        
    def process_local_image(image_data: bytes, model: "YOLOType", conf: float, iou: float, imgsz: int) -> Dict[str, Any]:
        return local_detection_service.process_image(image_data, model, conf, iou, imgsz)

    def check_local_oom_protection():
        try:
            import torch
            if torch.cuda.is_available():
                free_gb = torch.cuda.mem_get_info()[0] / (1024**3)
                threshold = cfg.get("api.oom_memory_threshold_gb", default=1.0)
                if free_gb < threshold:
                    raise HTTPException(503, f"显存不足，请稍后重试 (Free: {free_gb:.2f}GB)")
        except HTTPException:
            raise
        except Exception as e:
            logger.debug(f"检查显存失败或环境不支持: {e}")

    # 将所有隔离状态挂载在局部 SimpleNamespace 里作为依赖注入
    local_route_deps = SimpleNamespace(
        logger=logger,
        path_helper=path_helper,
        runtime=local_runtime,
        websocket_available=WEBSOCKET_AVAILABLE,
        detection_response_model=DetectionResponse,
        model_info_response_model=ModelInfoResponse,
        build_inference_params=build_inference_params,
        get_api_middleware=lambda: local_runtime.api_middleware,
        get_config=lambda: config,
        get_detect_semaphore=lambda: local_runtime.get_detect_semaphore(),
        get_model=get_local_model,
        process_image=process_local_image,
        check_oom_protection=check_local_oom_protection,
    )

    # 注册路由到这个独立的 app 实例上
    register_error_handlers(local_app, local_route_deps)
    register_health_routes(local_app, local_route_deps)
    register_model_routes(local_app, local_route_deps)
    register_detection_routes(local_app, local_route_deps)
    register_ops_routes(local_app, local_route_deps)
    register_auth_routes(local_app, local_route_deps)
    register_stream_routes(local_app, local_route_deps)
    register_industrial_routes(local_app, local_route_deps)

    # 局部应用中间件注册
    if local_runtime.api_middleware is not None:
        @local_app.middleware("http")
        async def auth_middleware(request, call_next):
            return await local_runtime.api_middleware.auth_middleware(request, call_next)

    @local_app.on_event("startup")
    async def startup_event():
        try:
            from yolov8.core.cluster_ha_manager import ClusterHAController
            ClusterHAController.instance().start()
            logger.info("FastAPI 启动事件 (local)：ClusterHAController 启动成功")
        except Exception as e:
            logger.error(f"ClusterHAController (local) 启动失败: {e}")

        try:
            from yolov8.core.experimental.self_healing.self_healing import self_healing_manager
            self_healing_manager.start_monitoring()
            logger.info("FastAPI 启动事件 (local)：SelfHealingManager 启动成功")
        except Exception as e:
            logger.error(f"SelfHealingManager (local) 启动失败: {e}")

    @local_app.on_event("shutdown")
    async def shutdown_event():
        try:
            from yolov8.core.cluster_ha_manager import ClusterHAController
            ClusterHAController.instance().stop()
            logger.info("FastAPI 关闭事件 (local)：ClusterHAController 停止成功")
        except Exception as e:
            logger.error(f"ClusterHAController (local) 停止失败: {e}")

        try:
            from yolov8.core.experimental.self_healing.self_healing import self_healing_manager
            self_healing_manager.stop_monitoring()
            logger.info("FastAPI 关闭事件 (local)：SelfHealingManager 停止成功")
        except Exception as e:
            logger.error(f"SelfHealingManager (local) 停止失败: {e}")

    return local_app


# 自动初始化默认全局应用实例
if FASTAPI_AVAILABLE:
    create_app(config)


# 提供模块级方法封装，直接指向并解耦全局服务
def get_model(model_path: Optional[str] = None) -> "YOLOType":
    """获取模型实例（带缓存）。"""
    if _detection_service:
        return _detection_service.get_model(model_path)
    raise RuntimeError("API detection service is not initialized")


def process_image(image_data: bytes, model: "YOLOType", conf: float, iou: float, imgsz: int) -> Dict[str, Any]:
    """处理图像检测。"""
    if _detection_service:
        return _detection_service.process_image(image_data, model, conf, iou, imgsz)
    raise RuntimeError("API detection service is not initialized")


def check_oom_protection():
    try:
        import torch
        if torch.cuda.is_available():
            free_gb = torch.cuda.mem_get_info()[0] / (1024**3)
            threshold = config.get("api.oom_memory_threshold_gb", default=1.0)
            if free_gb < threshold:
                raise HTTPException(503, f"显存不足，请稍后重试 (Free: {free_gb:.2f}GB)")
    except HTTPException:
        raise
    except Exception as e:
        logger.debug(f"检查显存失败或环境不支持: {e}")


def _normalize_detection_output(result: Any) -> List[Dict[str, Any]]:
    if _detection_service:
        return _detection_service.normalize_detection_output(result)
    return []


def _run_image_inference(
    model: "YOLOType",
    image: Any,
    cfg: Any,
    conf: Optional[float] = None,
    iou: Optional[float] = None,
    imgsz: Optional[int] = None,
) -> List[Dict[str, Any]]:
    params = build_inference_params(cfg, conf=conf, iou=iou, imgsz=imgsz)
    if _detection_service:
        return _detection_service.run_image_inference(
            model,
            image,
            conf=params["conf"],
            iou=params["iou"],
            imgsz=params["imgsz"],
        )
    return []


def run_api_server(host: str = "127.0.0.1", port: int = 8000, reload: bool = False):
    """
    运行API服务器
    """
    if not FASTAPI_AVAILABLE or app is None:
        logger.error("FastAPI未安装，无法启动API服务器")
        logger.error("安装命令: pip install fastapi uvicorn python-multipart")
        return
    
    try:
        import uvicorn
        logger.info(f"启动API服务器: http://{host}:{port}")
        logger.info(f"API文档: http://{host}:{port}/docs")
        uvicorn.run(app, host=host, port=port, reload=reload)
    except ImportError:
        logger.error("uvicorn未安装，无法启动API服务器")
        logger.error("安装命令: pip install uvicorn")
    except Exception as e:
        logger.error(f"启动API服务器失败: {e}")


def start_server(cfg=None):
    """Backward-compatible API startup entry used by main.py."""
    host = "127.0.0.1"
    port = 8000
    reload = False

    if cfg is not None:
        _refresh_api_runtime(cfg)
        host = cfg.get("api.host", host)
        port = int(cfg.get("api.port", port))
        reload = bool(cfg.get("api.reload", reload))

    run_api_server(host=host, port=port, reload=reload)


def init_api() -> bool:
    """
    初始化 API（依赖检查 + 运行前提示）。
    """
    if not FASTAPI_AVAILABLE or app is None:
        return False

    if not _INFERENCE_DEPS_AVAILABLE:
        logger.warning("API 将启动，但检测相关依赖缺失：请安装 ultralytics opencv-python numpy pillow")

    return True


if __name__ == "__main__":
    if init_api():
        host = config.get("api.host", "127.0.0.1")
        port = int(config.get("api.port", 8000))
        reload = bool(config.get("api.reload", False))
        run_api_server(host=host, port=port, reload=reload)
