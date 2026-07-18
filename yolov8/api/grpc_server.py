#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gRPC 模型服务。

提供模型推理、批量推理和流式推理接口。当前仓库没有提交生成后的
protobuf 模块，因此这里注册一个稳定的 JSON gRPC fallback 服务，
避免服务器启动后没有任何可调用 RPC。
"""

from __future__ import annotations

import base64
import io
import json
import logging
from concurrent import futures
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional

import grpc
import torch
from PIL import Image

from yolov8.utils.common.env_config import get_config_manager
from yolov8.utils.inference_config import get_inference_model_path

logger = logging.getLogger(__name__)

GRPC_MODEL_SERVICE_NAME = "yolov8.ModelService"
GRPC_PREDICT_METHOD = "Predict"
GRPC_PREDICT_BATCH_METHOD = "PredictBatch"
GRPC_STREAM_PREDICT_METHOD = "StreamPredict"


@dataclass(frozen=True)
class GrpcServerConfig:
    model_path: str
    bind_host: str
    port: int
    max_workers: int
    max_batch_size: int
    device: str


def _configured_value(config_manager: Any, key: str, default_key: Optional[str] = None) -> Any:
    value = config_manager.get(key, None)
    if value in (None, "") and default_key:
        value = config_manager.get(default_key, None)
    return value


def _resolve_grpc_device(device: Optional[str], config_manager: Any) -> str:
    configured = device or _configured_value(config_manager, "api.grpc.device", "prediction.device")
    if configured in (None, "", "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    return str(configured)


def resolve_grpc_server_config(
    *,
    config_manager: Any = None,
    model_path: Optional[str] = None,
    bind_host: Optional[str] = None,
    port: Optional[int] = None,
    max_workers: Optional[int] = None,
    max_batch_size: Optional[int] = None,
    device: Optional[str] = None,
) -> GrpcServerConfig:
    """Resolve gRPC server settings from the unified configuration layer."""
    cfg = config_manager or get_config_manager()
    configured_model = get_inference_model_path(cfg, default=_configured_value(cfg, "model.path"))
    resolved_model_path = model_path or configured_model
    resolved_bind_host = bind_host or _configured_value(cfg, "api.grpc.bind_host", "api.host")
    resolved_port = port if port is not None else _configured_value(cfg, "api.grpc.port", "cluster.port")
    resolved_workers = max_workers if max_workers is not None else _configured_value(cfg, "api.grpc.max_workers")
    resolved_batch_size = (
        max_batch_size if max_batch_size is not None else _configured_value(cfg, "api.grpc.max_batch_size")
    )

    missing = {
        "model_path": resolved_model_path,
        "bind_host": resolved_bind_host,
        "port": resolved_port,
        "max_workers": resolved_workers,
        "max_batch_size": resolved_batch_size,
    }
    missing_keys = [name for name, value in missing.items() if value in (None, "")]
    if missing_keys:
        raise ValueError(f"Missing gRPC server configuration: {', '.join(missing_keys)}")

    return GrpcServerConfig(
        model_path=str(resolved_model_path),
        bind_host=str(resolved_bind_host),
        port=int(resolved_port),
        max_workers=int(resolved_workers),
        max_batch_size=int(resolved_batch_size),
        device=_resolve_grpc_device(device, cfg),
    )


def _resolve_stop_poll_interval(config_manager: Any) -> float:
    raw_value = _configured_value(config_manager, "api.grpc.stop_poll_interval_sec")
    if raw_value in (None, ""):
        raise ValueError("Missing gRPC server configuration: stop_poll_interval_sec")
    interval = float(raw_value)
    if interval <= 0:
        raise ValueError("api.grpc.stop_poll_interval_sec must be positive")
    return interval


class ModelServicer:
    """gRPC 模型服务实现。"""

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: Optional[str] = None,
        max_batch_size: Optional[int] = None,
        config_manager: Any = None,
    ):
        """初始化 gRPC 模型服务。"""
        cfg = config_manager or get_config_manager()
        resolved_model_path = model_path or get_inference_model_path(cfg, default=_configured_value(cfg, "model.path"))
        resolved_batch_size = (
            max_batch_size if max_batch_size is not None else _configured_value(cfg, "api.grpc.max_batch_size")
        )
        if resolved_model_path in (None, "") or resolved_batch_size in (None, ""):
            raise ValueError("Missing gRPC model service configuration: model_path, max_batch_size")

        self.model_path = Path(str(resolved_model_path))
        self.device = _resolve_grpc_device(device, cfg)
        self.max_batch_size = int(resolved_batch_size)

        self.model = self._load_model()
        self.model.eval()
        self.model.to(self.device)

        logger.info("gRPC model service initialized")
        logger.info("  model: %s", self.model_path)
        logger.info("  device: %s", self.device)
        logger.info("  max batch size: %s", self.max_batch_size)

    def _load_model(self):
        """加载模型。"""
        from yolov8.core.unified_yolo import UnifiedYOLO

        return UnifiedYOLO(str(self.model_path))

    def Predict(self, request, context):
        """单张图片推理。"""
        try:
            img = Image.open(io.BytesIO(request.image_data)).convert("RGB")
            results = self.model.predict(img)
            return {
                "success": True,
                "detections": self._format_detections(results),
                "inference_time": results.get("inference_time", 0),
            }
        except Exception as exc:
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(f"推理失败: {exc}")
            return {"success": False, "error": str(exc)}

    def PredictBatch(self, request, context):
        """批量图片推理。"""
        try:
            images = [Image.open(io.BytesIO(image_data)).convert("RGB") for image_data in request.images]
            results = self.model.predict_batch(images, batch_size=self.max_batch_size)
            return {
                "success": True,
                "results": [self._format_detections(result) for result in results],
            }
        except Exception as exc:
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(f"批量推理失败: {exc}")
            return {"success": False, "error": str(exc)}

    def StreamPredict(self, request_iterator, context):
        """流式图片推理。"""
        for request in request_iterator:
            try:
                img = Image.open(io.BytesIO(request.image_data)).convert("RGB")
                results = self.model.predict(img)
                yield {
                    "success": True,
                    "frame_id": request.frame_id,
                    "detections": self._format_detections(results),
                    "inference_time": results.get("inference_time", 0),
                }
            except Exception as exc:
                yield {
                    "success": False,
                    "frame_id": getattr(request, "frame_id", ""),
                    "error": str(exc),
                }

    def _format_detections(self, results: Dict) -> List[Dict]:
        """格式化检测结果。"""
        detections = []

        if "boxes" in results:
            boxes = results["boxes"]
            for index in range(len(boxes)):
                detection = {
                    "bbox": boxes[index].tolist(),
                    "confidence": float(results.get("scores", [0])[index]),
                    "class_id": int(results.get("class_ids", [0])[index]),
                    "class_name": results.get("class_names", ["unknown"])[index],
                }
                detections.append(detection)

        return detections


def _json_default(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _serialize_json_response(response: Mapping[str, Any]) -> bytes:
    return json.dumps(response, ensure_ascii=False, default=_json_default).encode("utf-8")


def _decode_image_field(value: Any) -> bytes:
    if isinstance(value, bytes):
        return value
    if isinstance(value, str):
        return base64.b64decode(value.encode("ascii"))
    raise ValueError("image payload must be raw bytes or a base64 string")


def _load_json_payload(payload: bytes) -> Dict[str, Any]:
    if not payload:
        return {}
    try:
        decoded = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return {"image_data": payload}
    if not isinstance(decoded, dict):
        raise ValueError("gRPC JSON payload must be an object")
    return decoded


def _deserialize_predict_request(payload: bytes) -> SimpleNamespace:
    data = _load_json_payload(payload)
    return SimpleNamespace(
        image_data=_decode_image_field(data.get("image_data", b"")),
        frame_id=data.get("frame_id", ""),
    )


def _deserialize_batch_request(payload: bytes) -> SimpleNamespace:
    data = _load_json_payload(payload)
    images = data.get("images", [])
    if not isinstance(images, list):
        raise ValueError("images must be a list")
    return SimpleNamespace(images=[_decode_image_field(image) for image in images])


def register_model_service(server: grpc.Server, servicer: ModelServicer) -> None:
    """Register the model service on a gRPC server."""
    method_handlers = {
        GRPC_PREDICT_METHOD: grpc.unary_unary_rpc_method_handler(
            servicer.Predict,
            request_deserializer=_deserialize_predict_request,
            response_serializer=_serialize_json_response,
        ),
        GRPC_PREDICT_BATCH_METHOD: grpc.unary_unary_rpc_method_handler(
            servicer.PredictBatch,
            request_deserializer=_deserialize_batch_request,
            response_serializer=_serialize_json_response,
        ),
        GRPC_STREAM_PREDICT_METHOD: grpc.stream_stream_rpc_method_handler(
            servicer.StreamPredict,
            request_deserializer=_deserialize_predict_request,
            response_serializer=_serialize_json_response,
        ),
    }
    generic_handler = grpc.method_handlers_generic_handler(GRPC_MODEL_SERVICE_NAME, method_handlers)
    server.add_generic_rpc_handlers((generic_handler,))


def serve(
    model_path: Optional[str] = None,
    port: Optional[int] = None,
    max_workers: Optional[int] = None,
    device: Optional[str] = None,
    *,
    bind_host: Optional[str] = None,
    max_batch_size: Optional[int] = None,
    config_manager: Any = None,
    stop_event: Any = None,
):
    """启动 gRPC 服务。"""
    cfg = config_manager or get_config_manager()
    server_config = resolve_grpc_server_config(
        config_manager=cfg,
        model_path=model_path,
        bind_host=bind_host,
        port=port,
        max_workers=max_workers,
        max_batch_size=max_batch_size,
        device=device,
    )
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=server_config.max_workers))
    servicer = ModelServicer(
        server_config.model_path,
        device=server_config.device,
        max_batch_size=server_config.max_batch_size,
        config_manager=cfg,
    )
    register_model_service(server, servicer)

    bind_address = f"{server_config.bind_host}:{server_config.port}"
    server.add_insecure_port(bind_address)
    server.start()

    logger.info("gRPC server started")
    logger.info("  bind address: %s", bind_address)
    logger.info("  workers: %s", server_config.max_workers)
    logger.info("  device: %s", server_config.device)

    try:
        if stop_event is None:
            server.wait_for_termination()
        else:
            stop_poll_interval = _resolve_stop_poll_interval(cfg)
            while not stop_event.is_set():
                if server.wait_for_termination(timeout=stop_poll_interval):
                    return
            logger.info("gRPC server stop event received")
            server.stop(0)
            logger.info("gRPC server stopped")
    except KeyboardInterrupt:
        logger.info("gRPC server shutting down")
        server.stop(0)
        logger.info("gRPC server stopped")


if __name__ == "__main__":
    serve()
