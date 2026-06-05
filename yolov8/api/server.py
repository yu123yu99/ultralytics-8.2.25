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

# 创建FastAPI应用
if FASTAPI_AVAILABLE:
    app = FastAPI(
        title="YOLOv8 Local API",
        description="本地YOLOv8检测API服务器（无需联网）",
        version="1.0.0"
    )
    
    # 配置CORS（允许本地访问）
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # 本地使用，允许所有来源
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # ✅ 新增：API认证和限流中间件
    # 从配置读取认证设置（默认关闭，本地使用）
    auth_enabled = config.get('api.auth_enabled', default=False)
    rate_limit_enabled = config.get('api.rate_limit_enabled', default=True)
    auth_method_str = config.get('api.auth_method', default='api_key')
    
    # 转换认证方法
    auth_method_map = {
        'api_key': AuthMethod.API_KEY,
        'jwt': AuthMethod.JWT,
        'session': AuthMethod.SESSION,
        'none': AuthMethod.NONE
    }
    auth_method = auth_method_map.get(auth_method_str.lower(), AuthMethod.API_KEY)
    
    # 创建中间件
    api_middleware = create_api_middleware(
        auth_enabled=auth_enabled,
        rate_limit_enabled=rate_limit_enabled,
        auth_method=auth_method,
        max_requests=config.get('api.max_requests', default=100),
        time_window=config.get('api.time_window', default=60.0),
        logger=logger
    )
    
    # 添加认证中间件
    @app.middleware("http")
    async def auth_middleware(request, call_next):
        return await api_middleware.auth_middleware(request, call_next)
    
    # ✅ 增强：首先尝试从配置/环境变量加载静态 API Key 以确保部署安全和幂等性
    if auth_enabled:
        static_key = config.get('api.api_key') or os.getenv('YOLOV8_API_KEY')
        if static_key:
            import hashlib
            from yolov8.utils.api.api_auth import APIKey
            key_hash = hashlib.sha256(static_key.encode()).hexdigest()
            api_middleware.authenticator.api_keys['default'] = APIKey(
                key_id='default',
                key_hash=key_hash,
                permissions=['*'],
                expires_at=None
            )
            logger.info("✓ 静态 API 密钥配置加载成功（生产部署模式）")
        else:
            default_key = api_middleware.authenticator.create_api_key(
                key_id='default',
                permissions=['*'],  # 所有权限
                expires_in=None  # 永不过期
            )
            logger.info(f"默认API密钥已创建（开发模拟模式，仅显示一次）: {default_key}")
            logger.warning("请妥善保管API密钥，生产环境请修改默认密钥！")

    @app.on_event("startup")
    async def startup_event():
        try:
            from yolov8.core.cluster_ha_manager import ClusterHAController
            ClusterHAController.instance().start()
            logger.info("FastAPI 启动事件：ClusterHAController 启动成功")
        except Exception as e:
            logger.error(f"ClusterHAController 启动失败: {e}")

        try:
            from yolov8.core.experimental.self_healing.self_healing import self_healing_manager
            self_healing_manager.start_monitoring()
            logger.info("FastAPI 启动事件：SelfHealingManager 启动成功")
        except Exception as e:
            logger.error(f"SelfHealingManager 启动失败: {e}")

    @app.on_event("shutdown")
    async def shutdown_event():
        try:
            from yolov8.core.cluster_ha_manager import ClusterHAController
            ClusterHAController.instance().stop()
            logger.info("FastAPI 关闭事件：ClusterHAController 停止成功")
        except Exception as e:
            logger.error(f"ClusterHAController 停止失败: {e}")

        try:
            from yolov8.core.experimental.self_healing.self_healing import self_healing_manager
            self_healing_manager.stop_monitoring()
            logger.info("FastAPI 关闭事件：SelfHealingManager 停止成功")
        except Exception as e:
            logger.error(f"SelfHealingManager 停止失败: {e}")
else:
    app = None
    api_middleware = None


import asyncio

_api_runtime = ApiRuntime(
    config=config,
    logger=logger,
    fastapi_available=FASTAPI_AVAILABLE,
    app=app,
    create_api_middleware=create_api_middleware if FASTAPI_AVAILABLE else None,
    auth_method_enum=AuthMethod if FASTAPI_AVAILABLE else None,
)

_model_cache = _api_runtime.model_cache


def get_detect_semaphore():
    return _api_runtime.get_detect_semaphore()


def _build_api_middleware(current_config):
    return _api_runtime.build_api_middleware(current_config)


def _refresh_api_runtime(cfg=None, clear_model_cache: bool = False):
    global config, api_middleware
    _api_runtime.refresh(cfg, clear_model_cache=clear_model_cache)
    config = _api_runtime.config
    api_middleware = _api_runtime.api_middleware


_refresh_api_runtime(config)

_detection_service = DetectionService(
    runtime=_api_runtime,
    logger=logger,
    http_exception_cls=HTTPException if FASTAPI_AVAILABLE else RuntimeError,
    inference_deps_available=_INFERENCE_DEPS_AVAILABLE,
    cv2_module=cv2,
    np_module=np,
)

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


def _normalize_detection_output(result: Any) -> List[Dict[str, Any]]:
    return _detection_service.normalize_detection_output(result)


def _run_image_inference(
    model: "YOLOType",
    image: Any,
    cfg: Any,
    conf: Optional[float] = None,
    iou: Optional[float] = None,
    imgsz: Optional[int] = None,
) -> List[Dict[str, Any]]:
    params = build_inference_params(cfg, conf=conf, iou=iou, imgsz=imgsz)
    return _detection_service.run_image_inference(
        model,
        image,
        conf=params["conf"],
        iou=params["iou"],
        imgsz=params["imgsz"],
    )


def get_model(model_path: Optional[str] = None) -> "YOLOType":
    """获取模型实例（带缓存）。"""
    return _detection_service.get_model(model_path)


def process_image(image_data: bytes, model: "YOLOType", conf: float, iou: float, imgsz: int) -> Dict[str, Any]:
    """处理图像检测。"""
    return _detection_service.process_image(image_data, model, conf, iou, imgsz)


def _build_route_dependencies() -> SimpleNamespace:
    return SimpleNamespace(
        logger=logger,
        path_helper=path_helper,
        runtime=_api_runtime,
        websocket_available=WEBSOCKET_AVAILABLE,
        detection_response_model=DetectionResponse,
        model_info_response_model=ModelInfoResponse,
        build_inference_params=build_inference_params,
        get_api_middleware=lambda: api_middleware,
        get_config=lambda: config,
        get_detect_semaphore=get_detect_semaphore,
        get_model=lambda model_path=None: get_model(model_path),
        process_image=lambda *args, **kwargs: process_image(*args, **kwargs),
        check_oom_protection=check_oom_protection,
    )


if FASTAPI_AVAILABLE:
    _route_deps = _build_route_dependencies()
    register_error_handlers(app, _route_deps)
    register_health_routes(app, _route_deps)
    register_model_routes(app, _route_deps)
    register_detection_routes(app, _route_deps)

    register_ops_routes(app, _route_deps)
    register_auth_routes(app, _route_deps)
    register_stream_routes(app, _route_deps)
    register_industrial_routes(app, _route_deps)


def run_api_server(host: str = "127.0.0.1", port: int = 8000, reload: bool = False):
    """
    运行API服务器
    
    Args:
        host: 主机地址
        port: 端口号
        reload: 是否启用自动重载
    """
    if not FASTAPI_AVAILABLE:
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

    Returns:
        True 表示可以启动；False 表示当前环境缺少关键依赖。
    """
    if not FASTAPI_AVAILABLE or app is None:
        # 已在 run_api_server 里输出更详细的安装提示
        return False

    # 推理依赖并非启动 uvicorn 的硬门槛，但如果缺失，检测端点无法工作；这里给出明确提示。
    if not _INFERENCE_DEPS_AVAILABLE:
        logger.warning("API 将启动，但检测相关依赖缺失：请安装 ultralytics opencv-python numpy pillow")

    return True


if __name__ == "__main__":
    if init_api():
        host = config.get("api.host", "127.0.0.1")
        port = int(config.get("api.port", 8000))
        reload = bool(config.get("api.reload", False))
        run_api_server(host=host, port=port, reload=reload)


# =============================================================================
# 以下由部署智能体追加（2026-02-21）
# create_app 工厂函数 + 标准 /detect + /health 端点
# 满足 QA 测试要求的接口契约：
#   POST /detect  → {"success": bool, "detections": List[Dict]}
#   GET  /health  → {"status": "ok", "gpu_available": bool, "vram_free_gb": float}
# =============================================================================

def create_app(cfg=None):
    """
    FastAPI 应用工厂函数（供测试和生产调用）。

    Args:
        cfg: ConfigManager 实例，若为 None 则使用全局配置

    Returns:
        已注册完整路由的 FastAPI 应用实例

    Example::
        from yolov8.api.server import create_app
        app = create_app(cfg)
        client = TestClient(app)
    """
    if not FASTAPI_AVAILABLE:
        raise ImportError("FastAPI 未安装，请运行: pip install fastapi uvicorn")

    if cfg is None:
        from yolov8.utils.config import get_config
        cfg = get_config()
        _refresh_api_runtime(cfg, clear_model_cache=True)
        return app

    # 动态实例化一个完全隔离的 FastAPI 实例、中间件以及 DetectionService
    local_app = FastAPI(
        title="YOLOv8 Local API",
        description="本地YOLOv8检测API服务器（无需联网）",
        version="1.0.0"
    )
    
    # 配置CORS（允许本地访问）
    local_app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # 本地使用，允许所有来源
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 创建独立的 ApiRuntime 并初始化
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

    local_detection_service = DetectionService(
        runtime=local_runtime,
        logger=logger,
        http_exception_cls=HTTPException if FASTAPI_AVAILABLE else RuntimeError,
        inference_deps_available=_INFERENCE_DEPS_AVAILABLE,
        cv2_module=cv2,
        np_module=np,
    )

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
        get_config=lambda: cfg,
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
