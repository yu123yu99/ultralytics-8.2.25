#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
实时流API模块
支持WebSocket实时视频流处理
"""

from __future__ import annotations

import asyncio
import base64
import cv2
import numpy as np
import logging
import time
from typing import Optional, Dict, Any
from pathlib import Path

try:
    from fastapi import WebSocket, WebSocketDisconnect

    WEBSOCKET_AVAILABLE = True
except ImportError:
    WEBSOCKET_AVAILABLE = False

try:
    from ultralytics import YOLO

    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False


class RealtimeStreamProcessor:
    """
    实时流处理器
    通过WebSocket处理实时视频流
    """

    def __init__(self, model_path: str, logger: Optional[logging.Logger] = None):
        """
        初始化实时流处理器

        Args:
            model_path: 模型路径
            logger: 日志记录器
        """
        if not WEBSOCKET_AVAILABLE:
            raise ImportError("WebSocket支持需要fastapi和websockets")

        self.logger = logger or logging.getLogger(__name__)
        self.model_path = model_path

        if YOLO_AVAILABLE:
            try:
                self.model = YOLO(model_path)
            except Exception as e:
                self.logger.error(f"加载模型失败: {e}")
                self.model = None
        else:
            self.model = None

        self.active_connections: Dict[str, WebSocket] = {}
        self._total_frames_processed = 0

    async def connect(self, websocket: WebSocket, client_id: str, *, accept: bool = True):
        """接受WebSocket连接"""
        if accept:
            await websocket.accept()
        self.active_connections[client_id] = websocket
        self.logger.info(f"客户端已连接: {client_id}")

    async def disconnect(self, client_id: str):
        """断开WebSocket连接"""
        if client_id in self.active_connections:
            del self.active_connections[client_id]
            self.logger.info(f"客户端已断开: {client_id}")

    async def process_frame(
        self, client_id: str, frame_data: str, conf: float = 0.25, iou: float = 0.45
    ) -> Optional[Dict[str, Any]]:
        """
        处理单帧

        Args:
            client_id: 客户端ID
            frame_data: Base64编码的帧数据
            conf: 置信度阈值
            iou: IoU阈值

        Returns:
            处理结果
        """
        if self.model is None:
            return None

        try:
            # 🔴 [防死锁改造]: 解码和预测均为重度阻塞型同步代码，若处于协程体内必须剥离！
            # 将它们扔进独立的线程池中，确保 FastAPI 能并行接待上千个 Websocket 甚至提供心跳不断连
            def _sync_decode_and_predict():
                image_bytes = base64.b64decode(frame_data)
                nparr = np.frombuffer(image_bytes, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

                if frame is None:
                    return None

                # 执行检测
                return self.model.predict(source=frame, conf=conf, iou=iou, verbose=False)

            results = await asyncio.to_thread(_sync_decode_and_predict)
            
            if results is None:
                return None

            self._total_frames_processed += 1

            # ✅ 性能优化：直接提取结果张量，减少构建开销
            detections = []
            if results and len(results) > 0:
                result = results[0]
                if hasattr(result, "boxes") and result.boxes is not None:
                    boxes = result.boxes
                    # 批量获取数据，减少循环内的 .cpu().numpy() 调用
                    cls_ids = boxes.cls.cpu().numpy()
                    confs = boxes.conf.cpu().numpy()
                    xyxys = boxes.xyxy.cpu().numpy()
                    
                    for i in range(len(boxes)):
                        detections.append({
                            "class_id": int(cls_ids[i]),
                            "confidence": float(confs[i]),
                            "bbox": xyxys[i].tolist(),
                        })

            return {"success": True, "detections": detections, "frame_count": self._total_frames_processed}

        except Exception as e:
            self.logger.error(f"处理帧失败: {e}")
            return {"success": False, "error": str(e)}

    async def send_result(self, client_id: str, result: Dict[str, Any]):
        """发送结果到客户端"""
        if client_id in self.active_connections:
            try:
                await self.active_connections[client_id].send_json(result)
            except Exception as e:
                self.logger.error(f"发送结果失败: {e}")

    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            "active_connections": len(self.active_connections),
            "total_frames_processed": self._total_frames_processed,
        }


def create_realtime_stream_processor(
    model_path: str, logger: Optional[logging.Logger] = None
) -> RealtimeStreamProcessor:
    """创建实时流处理器实例"""
    return RealtimeStreamProcessor(model_path=model_path, logger=logger)
