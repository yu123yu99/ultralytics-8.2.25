#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
本地REST API服务器
提供图像检测、视频检测、模型管理等API端点
无需联网，完全本地运行
"""

import asyncio
import math
import sys
from pathlib import Path
from types import SimpleNamespace

# 仅在脚本直接运行时补充工程根路径，避免全局污染
if __package__ is None:
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from typing import Optional, List, Dict, Any, TYPE_CHECKING

try:
    from fastapi import FastAPI, HTTPException, Request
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
from yolov8.utils.inference_config import (
    build_inference_params,
    get_inference_model_path,
)
from yolov8.api.auxiliary_services import ApiAuxiliaryServices
from yolov8.api.background_services import ApiBackgroundServices
from yolov8.api.detection_service import DetectionService
from yolov8.api.runtime import ApiRuntime
from yolov8.version import __version__

# FastAPI/Starlette 相关依赖在部分环境可能未安装：
# 将依赖性导入放到 FASTAPI_AVAILABLE 分支里，保证“仅导入模块”不会直接崩溃。
if FASTAPI_AVAILABLE:
    from yolov8.api.auth_routes import register_auth_routes
    from yolov8.api.backend_metrics_routes import register_backend_metrics_routes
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
    from yolov8.core.inference.inference_engine import (
        InferenceEngine as YOLOType,
    )  # pragma: no cover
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

# 全局状态占位符，在 create_app()/run_api_server() 首次调用时初始化
app = None
api_middleware = None
_api_runtime = None
_model_cache = None
_detection_service = None
_background_services = ApiBackgroundServices(logger)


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
    backend_status: Dict[str, Any] = Field(default_factory=dict)
    image_size: tuple


class ModelInfoResponse(BaseModel):
    """模型信息响应"""

    model_path: str
    model_size_mb: float
    classes: List[str]
    input_size: tuple
    device: str


def _get_config_value(cfg: Any, key: str, default: Any = None) -> Any:
    try:
        return cfg.get(key, default=default)
    except TypeError:
        return cfg.get(key, default)
    except Exception:
        return default


def _get_config_list(cfg: Any, key: str, default: List[str]) -> List[str]:
    value = _get_config_value(cfg, key, None)
    if value in (None, ""):
        return list(default)
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value if str(item)]
    return list(default)


def _get_config_bool(cfg: Any, key: str, default: bool) -> bool:
    value = _get_config_value(cfg, key, default)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _get_positive_config_float(cfg: Any, key: str) -> float:
    value = _get_config_value(cfg, key, None)
    if isinstance(value, bool):
        raise ValueError(f"{key} must be a positive number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be a positive number") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{key} must be a positive number")
    return number


def _build_cors_options(cfg: Any) -> Dict[str, Any]:
    allow_origins = _get_config_list(
        cfg,
        "api.cors.allow_origins",
        ["http://127.0.0.1", "http://localhost"],
    )
    allow_credentials = _get_config_bool(cfg, "api.cors.allow_credentials", False)
    if "*" in allow_origins and allow_credentials:
        logger.warning(
            "API CORS credentials disabled because wildcard origins are configured"
        )
        allow_credentials = False

    return {
        "allow_origins": allow_origins,
        "allow_credentials": allow_credentials,
        "allow_methods": _get_config_list(
            cfg,
            "api.cors.allow_methods",
            ["GET", "POST", "DELETE", "OPTIONS"],
        ),
        "allow_headers": _get_config_list(
            cfg,
            "api.cors.allow_headers",
            ["Authorization", "Content-Type", "X-API-Key", "X-Session-ID"],
        ),
    }


def _shutdown_notification_hub_if_loaded() -> bool:
    """Shut down the notification singleton without cold-importing the subsystem."""
    notification_module = sys.modules.get("yolov8.apps.notification_hub")
    if notification_module is None:
        return True
    notification_hub = getattr(notification_module, "NotificationHub", None)
    if notification_hub is None:
        return False
    return bool(notification_hub.shutdown_instance())


async def _run_background_service_call(callback):
    """Finish lifecycle mutations even when the surrounding ASGI task is cancelled."""
    worker = asyncio.create_task(asyncio.to_thread(callback))
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        await worker
        raise


def create_app(
    cfg=None,
    *,
    register_global: Optional[bool] = None,
) -> Optional[FastAPI]:
    """
    FastAPI 应用工厂函数（供测试和生产调用）。
    """
    global app, api_middleware, config, _api_runtime, _model_cache, _detection_service

    if not FASTAPI_AVAILABLE:
        raise ImportError("FastAPI 未安装，请运行: pip install fastapi uvicorn")

    use_default_config = cfg is None
    if register_global is None:
        register_global = use_default_config

    # 1. 延迟防循环自调用递归
    if use_default_config:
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
        version=__version__,
    )

    local_app.add_middleware(CORSMiddleware, **_build_cors_options(cfg))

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
    if register_global and app is None:
        app = local_app
        config = cfg
        api_middleware = local_runtime.api_middleware
        _api_runtime = local_runtime
        _model_cache = local_runtime.model_cache
        _detection_service = local_detection_service

    # 下方是依赖注入所需的局部函数封装
    def get_local_model(model_path: Optional[str] = None) -> "YOLOType":
        return local_detection_service.get_model(model_path)

    def process_local_image(
        image_data: bytes, model: "YOLOType", conf: float, iou: float, imgsz: int
    ) -> Dict[str, Any]:
        return local_detection_service.process_image(
            image_data, model, conf, iou, imgsz
        )

    def check_local_oom_protection():
        try:
            import torch

            if torch.cuda.is_available():
                free_gb = torch.cuda.mem_get_info()[0] / (1024**3)
                threshold = _get_positive_config_float(
                    local_runtime.config,
                    "api.oom_memory_threshold_gb",
                )
                if free_gb < threshold:
                    raise HTTPException(
                        503, f"显存不足，请稍后重试 (Free: {free_gb:.2f}GB)"
                    )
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
        get_config=lambda: local_runtime.config,
        get_detect_semaphore=lambda: local_runtime.get_detect_semaphore(),
        get_model=get_local_model,
        process_image=process_local_image,
        check_oom_protection=check_local_oom_protection,
    )

    # 注册路由到这个独立的 app 实例上
    register_error_handlers(local_app, local_route_deps)
    register_health_routes(local_app, local_route_deps)
    register_backend_metrics_routes(local_app, local_route_deps)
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
            return await local_runtime.api_middleware.auth_middleware(
                request, call_next
            )

    @local_app.on_event("startup")
    async def startup_event():
        if getattr(local_app.state, "background_services_acquired", False):
            return
        local_app.state.background_services_acquired = True
        owners = await _run_background_service_call(_background_services.acquire)
        logger.info("FastAPI 后台服务生命周期已接入，当前应用数: %d", owners)

    @local_app.on_event("shutdown")
    async def shutdown_event():
        release = None
        if getattr(local_app.state, "background_services_acquired", False):
            try:
                release = await _run_background_service_call(
                    _background_services.release
                )
            finally:
                local_app.state.background_services_acquired = False

        if release is not None and release.last_owner:
            try:
                if _shutdown_notification_hub_if_loaded():
                    logger.info("FastAPI 关闭事件：通知中心未启动或投递队列已排空")
                else:
                    logger.error("FastAPI 关闭事件：通知投递队列未在超时内排空")
            except Exception:
                logger.exception("FastAPI 关闭事件：NotificationHub 停止失败")

        try:
            await asyncio.to_thread(local_runtime.close)
            logger.info("FastAPI 关闭事件：模型缓存已释放")
        except Exception:
            logger.exception("FastAPI 关闭事件：API runtime 停止失败")

    return local_app


# 提供模块级方法封装，直接指向并解耦全局服务
def get_model(model_path: Optional[str] = None) -> "YOLOType":
    """获取模型实例（带缓存）。"""
    if _detection_service:
        return _detection_service.get_model(model_path)
    raise RuntimeError("API detection service is not initialized")


def process_image(
    image_data: bytes, model: "YOLOType", conf: float, iou: float, imgsz: int
) -> Dict[str, Any]:
    """处理图像检测。"""
    if _detection_service:
        return _detection_service.process_image(image_data, model, conf, iou, imgsz)
    raise RuntimeError("API detection service is not initialized")


def check_oom_protection():
    try:
        import torch

        if torch.cuda.is_available():
            free_gb = torch.cuda.mem_get_info()[0] / (1024**3)
            threshold = _get_positive_config_float(
                config,
                "api.oom_memory_threshold_gb",
            )
            if free_gb < threshold:
                raise HTTPException(
                    503, f"显存不足，请稍后重试 (Free: {free_gb:.2f}GB)"
                )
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


def reload_model_weights(model_path: Optional[str] = None) -> bool:
    """
    重载指定权重对应的推理模型（通过清除 model_cache 缓存）。
    当自动微调执行器生成最佳权重后，调用此方法清理缓存，以便下次推理时重载。
    """
    if _api_runtime is not None:
        if model_path is None:
            model_path = getattr(_api_runtime, "current_model_path", None)
        if model_path and _api_runtime.discard_cached_model(model_path):
            logger.info(
                "[Server] 已成功清理推理模型缓存，下次推理将重载新权重: %s", model_path
            )
            return True
    return False


def run_api_server(
    host: str = "127.0.0.1",
    port: int | None = None,
    reload: bool = False,
):
    """
    运行API服务器
    """
    from yolov8.utils.system.runtime_defaults import resolve_api_port

    port = resolve_api_port(None) if port is None else port
    if not FASTAPI_AVAILABLE:
        logger.error("FastAPI未安装，无法启动API服务器")
        logger.error("安装命令: pip install fastapi uvicorn python-multipart")
        return

    try:
        import uvicorn

        server_app = app or create_app()
        if server_app is None:
            logger.error("API应用初始化失败，无法启动API服务器")
            return
        logger.info(f"启动API服务器: http://{host}:{port}")
        logger.info(f"API文档: http://{host}:{port}/docs")
        uvicorn_app = "yolov8.api.server:create_app" if reload else server_app
        uvicorn.run(
            uvicorn_app,
            host=host,
            port=port,
            reload=reload,
            factory=reload,
        )
    except ImportError:
        logger.error("uvicorn未安装，无法启动API服务器")
        logger.error("安装命令: pip install uvicorn")
    except Exception as e:
        logger.error(f"启动API服务器失败: {e}")


def start_server(cfg=None):
    """Backward-compatible API startup entry used by main.py."""
    from yolov8.utils.system.runtime_defaults import config_get, resolve_api_port

    host = "127.0.0.1"
    port = resolve_api_port(cfg)
    reload = False

    if cfg is not None:
        if app is None:
            create_app(cfg, register_global=True)
        else:
            _refresh_api_runtime(cfg)
        host = config_get(cfg, "api.host", host)
        reload = bool(config_get(cfg, "api.reload", reload))

    auxiliary_services = None
    if cfg is not None:
        auxiliary_services = ApiAuxiliaryServices(
            logger=logger,
            process_shutdown_timeout_sec=_get_positive_config_float(
                cfg,
                "api.auxiliary_shutdown_timeout_sec",
            ),
        )

    # 启动 OPC-UA 握手监听器（解耦设计，安全自愈，不卡启动）
    _handshake_manager = None
    if cfg is not None and bool(cfg.get("opcua.handshake.enabled", False)):
        try:
            import os
            import numpy as np
            from yolov8.core.protocols.handshake_manager import OPCUAHandshakeManager

            def handshake_trigger_callback() -> str:
                if _detection_service is None:
                    return "ERROR: Detection service unavailable"

                # 1. 抓取图片（自适应视频源或生成 Mock 图像）
                img = None
                video_src = cfg.get("stress_test.video_source", "")
                if video_src and os.path.exists(video_src):
                    cap = cv2.VideoCapture(video_src)
                    if cap.isOpened():
                        ret, frame = cap.read()
                        if ret:
                            img = frame
                        cap.release()

                if img is None:
                    # 摄像头或文件读取失败，生成带白块的 Mock 图像（供 YOLO 和异常检测测试）
                    img = np.zeros((480, 640, 3), dtype=np.uint8)
                    cv2.rectangle(img, (200, 150), (440, 330), (255, 255, 255), -1)
                    cv2.putText(
                        img,
                        "PLC TRIGGER",
                        (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.0,
                        (0, 255, 0),
                        2,
                    )

                _, buffer = cv2.imencode(".jpg", img)
                image_bytes = buffer.tobytes()

                # 2. 执行级联推理
                model_path = get_inference_model_path(cfg)
                model = _detection_service.get_model(model_path)

                conf = float(cfg.get("prediction.conf", 0.25))
                iou = float(cfg.get("prediction.iou", 0.45))
                imgsz = int(cfg.get("prediction.imgsz", 640))

                res = _detection_service.process_image(
                    image_bytes, model, conf, iou, imgsz
                )

                # 3. 规整结果为 String
                has_anomaly = res.get("anomaly_result", {}).get("has_anomaly", False)
                det_count = len(res.get("detections", []))
                ocr_texts = [
                    d["ocr_text"] for d in res.get("detections", []) if "ocr_text" in d
                ]

                if has_anomaly:
                    return f"NG: Anomaly Detected (score: {res['anomaly_result']['anomaly_score']:.2f})"
                elif ocr_texts:
                    return f"OK: OCR Texts: {', '.join(ocr_texts)}"
                else:
                    return f"OK: Detections count: {det_count}"

            _handshake_manager = OPCUAHandshakeManager(cfg, handshake_trigger_callback)
            _handshake_manager.start()
            auxiliary_services.add(
                "OPC-UA handshake manager",
                _handshake_manager.stop,
            )
            logger.info("OPC-UA 双向握手监听线程已成功注册并后台运行。")
        except Exception as e:
            logger.error(f"启动 OPC-UA 握手监听器失败: {e}", exc_info=True)

    # 启动无人值守增量微调执行器（解耦设计，按需自启动，不阻碍主进程启动）
    _auto_finetune_executor = None
    if cfg is not None and bool(cfg.get("auto_finetune.enabled", False)):
        try:
            from yolov8.data.auto_finetune_executor import AutoFinetuneExecutor

            _auto_finetune_executor = AutoFinetuneExecutor.instance(cfg)
            _auto_finetune_executor.start()
            auxiliary_services.add(
                "automatic finetune executor",
                _auto_finetune_executor.stop,
            )
            logger.info("数据飞轮无人值守重训执行器已成功注册并后台运行。")
        except Exception as e:
            logger.error(f"启动数据飞轮无人值守重训执行器失败: {e}", exc_info=True)

    # 启动看门狗守护进程（解耦设计，跨进程独立守护）
    _watchdog_process = None
    if cfg is not None and bool(cfg.get("watchdog.enabled", False)):
        try:
            import sys
            import subprocess
            from yolov8.utils.common.env_config import get_config_manager

            # 获取当前配置文件的路径
            config_mgr = get_config_manager()
            config_path = getattr(config_mgr, "_config_path", "config.yaml")

            # 构建看门狗拉起命令，传入本进程 PID 作为 --parent-pid
            watchdog_script = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "watchdog_daemon.py"
            )
            cmd = [
                sys.executable,
                watchdog_script,
                "--config",
                os.path.abspath(config_path),
                "--parent-pid",
                str(os.getpid()),
            ]

            # 使用 Popen 后台拉起看门狗，避免阻塞
            creation_flags = 0
            if sys.platform == "win32":
                creation_flags = subprocess.CREATE_NEW_PROCESS_GROUP

            _watchdog_process = subprocess.Popen(  # noqa: S603 - sys.executable, fixed script
                cmd,
                creationflags=creation_flags,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
            )

            auxiliary_services.add_process(
                "API watchdog process",
                _watchdog_process,
            )
            logger.info("系统级灾后重建看门狗进程已在后台成功拉起。")
        except Exception as e:
            logger.error(f"启动看门狗守护进程失败: {e}", exc_info=True)

    try:
        run_api_server(host=host, port=port, reload=reload)
    finally:
        if auxiliary_services is not None:
            auxiliary_services.close()


def init_api() -> bool:
    """
    初始化 API（依赖检查 + 运行前提示）。
    """
    if not FASTAPI_AVAILABLE:
        return False

    if app is None:
        create_app()

    if not _INFERENCE_DEPS_AVAILABLE:
        logger.warning(
            "API 将启动，但检测相关依赖缺失：请安装 ultralytics opencv-python numpy pillow"
        )

    return True


if __name__ == "__main__":
    if init_api():
        host = config.get("api.host", "127.0.0.1")
        from yolov8.utils.system.runtime_defaults import resolve_api_port

        port = resolve_api_port(config)
        reload = bool(config.get("api.reload", False))
        run_api_server(host=host, port=port, reload=reload)
