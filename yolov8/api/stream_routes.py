#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Realtime websocket routes for the local API server."""

import time


def register_stream_routes(app, deps) -> None:
    from fastapi import WebSocket, WebSocketDisconnect

    @app.websocket("/ws/detect/stream")
    async def websocket_detect_stream(websocket: WebSocket):
        if not deps.websocket_available:
            await websocket.close(code=1003, reason="WebSocket not available")
            return

        try:
            from yolov8.utils.realtime_stream_api import create_realtime_stream_processor

            await websocket.accept()
            config = deps.get_config()
            config_data = await websocket.receive_json()
            model_path = config_data.get(
                "model_path",
                config.get("model.paths.predict", default=config.get("model.path", default=None)),
            )
            conf = config_data.get("conf", config.get("prediction.conf", default=None))
            iou = config_data.get("iou", config.get("prediction.iou", default=None))

            processor = create_realtime_stream_processor(model_path, deps.logger)
            client_id = f"client_{int(time.time())}"
            await processor.connect(websocket, client_id)

            try:
                while True:
                    data = await websocket.receive_json()
                    if data.get("type") == "frame":
                        frame_data = data.get("frame")
                        if frame_data:
                            result = await processor.process_frame(
                                client_id=client_id,
                                frame_data=frame_data,
                                conf=conf,
                                iou=iou,
                            )
                            if result:
                                await websocket.send_json(result)
                    elif data.get("type") == "config":
                        conf = data.get("conf", conf)
                        iou = data.get("iou", iou)
                    elif data.get("type") == "close":
                        break
            except WebSocketDisconnect:
                deps.logger.info("WebSocket客户端断开: %s", client_id)
            finally:
                await processor.disconnect(client_id)
        except Exception as exc:
            deps.logger.error("WebSocket流处理失败: %s", exc)
            try:
                await websocket.close(code=1011, reason=str(exc))
            except (ConnectionError, RuntimeError, AttributeError) as close_error:
                deps.logger.debug("WebSocket关闭失败（已忽略）: %s", close_error)
