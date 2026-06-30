#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gRPC模型服务器
提供高性能的模型推理服务，支持流式预测和批量处理
"""

import grpc
from concurrent import futures
from dataclasses import dataclass
import logging
import time
import torch
import numpy as np
from typing import List, Dict, Any, Iterator, Optional
from pathlib import Path
import io
from PIL import Image

from yolov8.utils.common.env_config import get_config_manager
from yolov8.utils.inference_config import get_inference_model_path

logger = logging.getLogger(__name__)

# 需要先定义Protocol Buffer文件并生成Python代码
# 这里提供示例实现框架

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
    """gRPC模型服务实现"""
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        device: Optional[str] = None,
        max_batch_size: Optional[int] = None,
        config_manager: Any = None,
    ):
        """
        初始化gRPC服务
        Args:
            model_path: 模型文件路径
            device: 推理设备
            max_batch_size: 最大批处理大小
        """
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
        
        # 加载模型
        self.model = self._load_model()
        self.model.eval()
        self.model.to(self.device)

        logger.info("gRPC model service initialized")
        logger.info("  model: %s", self.model_path)
        logger.info("  device: %s", self.device)
        logger.info("  max batch size: %s", self.max_batch_size)
    
    def _load_model(self):
        """加载模型"""
        from yolov8.core.unified_yolo import UnifiedYOLO
        model = UnifiedYOLO(str(self.model_path))
        return model
    
    def Predict(self, request, context):
        """
        单次预测请求
        Args:
            request: 包含图像数据的请求
            context: gRPC上下文
        Returns:
            预测结果响应
        """
        try:
            # 解析图像数据
            image_bytes = request.image_data
            img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
            
            # 执行推理
            results = self.model.predict(img)
            
            # 构建响应
            response = {
                'success': True,
                'detections': self._format_detections(results),
                'inference_time': results.get('inference_time', 0)
            }
            
            return response
        
        except Exception as e:
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(f"推理失败: {str(e)}")
            return {'success': False, 'error': str(e)}
    
    def PredictBatch(self, request, context):
        """
        批量预测请求
        Args:
            request: 包含多个图像的请求
            context: gRPC上下文
        Returns:
            批量预测结果
        """
        try:
            images = []
            for image_data in request.images:
                img = Image.open(io.BytesIO(image_data)).convert('RGB')
                images.append(img)
            
            # 批量推理
            results = self.model.predict_batch(images, batch_size=self.max_batch_size)
            
            response = {
                'success': True,
                'results': [self._format_detections(r) for r in results]
            }
            
            return response
        
        except Exception as e:
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(f"批量推理失败: {str(e)}")
            return {'success': False, 'error': str(e)}
    
    def StreamPredict(self, request_iterator, context):
        """
        流式预测（例如视频流）
        Args:
            request_iterator: 图像流迭代器
            context: gRPC上下文
        Yields:
            逐帧预测结果
        """
        for request in request_iterator:
            try:
                # 处理单帧
                image_bytes = request.image_data
                img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
                
                # 推理
                results = self.model.predict(img)
                
                # 返回结果
                yield {
                    'success': True,
                    'frame_id': request.frame_id,
                    'detections': self._format_detections(results),
                    'inference_time': results.get('inference_time', 0)
                }
            
            except Exception as e:
                yield {
                    'success': False,
                    'frame_id': request.frame_id,
                    'error': str(e)
                }
    
    def _format_detections(self, results: Dict) -> List[Dict]:
        """格式化检测结果"""
        detections = []
        
        if 'boxes' in results:
            boxes = results['boxes']
            for i in range(len(boxes)):
                detection = {
                    'bbox': boxes[i].tolist(),
                    'confidence': float(results.get('scores', [0])[i]),
                    'class_id': int(results.get('class_ids', [0])[i]),
                    'class_name': results.get('class_names', ['unknown'])[i]
                }
                detections.append(detection)
        
        return detections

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
    """
    启动gRPC服务器
    Args:
        model_path: 模型路径
        port: 服务端口
        max_workers: 最大工作线程数
        device: 推理设备
    """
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
    
    # 注册服务（需要先定义.proto文件并生成代码）
    # add_ModelServiceServicer_to_server(servicer, server)
    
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

if __name__ == '__main__':
    serve()
