#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Web 镜像推送引擎 (Web Mirror Link)
实现跨端视频流与数据同步。
"""

from flask import Flask, Response, render_template_string
import cv2
import threading
import queue
import time
import base64
import logging
from typing import Any

from yolov8.core.protocol_runtime_config import (
    int_or_default,
    load_runtime_config,
    web_mirror_defaults,
)

logger = logging.getLogger(__name__)

# --- 依赖检测与保护 (Dependency Shield) ---
try:
    from flask_socketio import SocketIO, emit
    import eventlet

    HAS_SOCKETIO = True
except ImportError:
    HAS_SOCKETIO = False
# ----------------------------------------


class WebMirrorServer(threading.Thread):
    """跨端实时镜像服务器 (具备依赖感知的自适应版)"""

    def __init__(self, port: int | None = None, host: str | None = None, cfg: Any = None):
        super().__init__()
        self._cfg = load_runtime_config(cfg)
        defaults = web_mirror_defaults(self._cfg)
        self.host = str(host or defaults.get("host") or "")
        self.port = int_or_default(port if port is not None else defaults.get("port"), 0)
        self.app = Flask(__name__)
        self.frame_queue = queue.Queue(maxsize=1)
        self.daemon = True
        self.running = True
        self.socketio = None

        if HAS_SOCKETIO:
            # 只有在依赖存在时才初始化 SocketIO
            self.socketio = SocketIO(self.app, cors_allowed_origins="*", async_mode="eventlet")
            self.socketio.on_event("connect", self._on_connect)
            self.socketio.on_event("control_signal", self._on_control_signal)
            logger.info("[WebMirror] Turbo link active: http://%s:%s", self.host, self.port)
        else:
            logger.warning("[WebMirror] flask-socketio or eventlet missing. Web UI partially disabled.")
            logger.info("[WebMirror] Install optional dependencies with: pip install flask-socketio eventlet")

        # 基础 HTTP 路由 (始终尝试保留)
        self.app.add_url_rule("/", "index", self._index)
        self.app.add_url_rule("/video_feed", "video_feed", self._video_feed)

        self.current_stats = {}

    def _index(self):
        """Web 主页面模板 (增加依赖状态监测)"""
        ws_init = "const socket = io();" if HAS_SOCKETIO else "const socket = null;"
        html = f"""
        <html>
        <head>
            <title>YOLOSHOW Commander v2</title>
            <script src="https://cdn.socket.io/4.5.4/socket.io.min.js"></script>
            <style>
                body {{ background: #020617; color: #00FFAA; font-family: 'Segoe UI', monospace; text-align: center; overflow: hidden; }}
                .grid-bg {{ 
                    position: fixed; top:0; left:0; width:100%; height:100%; 
                    background-image: radial-gradient(#1e293b 1px, transparent 1px); background-size: 30px 30px; z-index:-1;
                }}
                .container {{ display: flex; flex-direction: column; align-items: center; justify-content: center; height: 100vh; }}
                canvas {{ border: 2px solid #00FFAA; box-shadow: 0 0 20px rgba(0,255,170,0.3); border-radius: 4px; max-height: 70vh; }}
                .ctrl-panel {{ margin-top:20px; display:flex; gap:10px; }}
                button {{ background: transparent; border: 1px solid #00FFAA; color:#00FFAA; padding: 10px 20px; cursor:pointer; }}
                button:hover {{ background: #00FFAA; color: #000; }}
            </style>
        </head>
        <body>
            <div class="grid-bg"></div>
            <div class="container">
                <h2 style="letter-spacing:4px">AUTO-SYNC COMMANDER</h2>
                <canvas id="videoCanvas"></canvas>
                <div id="status" style="font-size:12px; margin:10px">WS: SEARCHING...</div>
            </div>
            <script>
                {ws_init}
                const canvas = document.getElementById('videoCanvas');
                const ctx = canvas.getContext('2d');
                const stat = document.getElementById('status');
                
                if(socket) {{
                    socket.on('connect', () => {{ stat.innerText = 'WS: LINKED | MODE: TURBO'; }});
                    socket.on('stream_frame', (data) => {{
                        const img = new Image();
                        img.onload = () => {{
                            canvas.width = img.width; canvas.height = img.height;
                            ctx.drawImage(img, 0, 0);
                        }};
                        img.src = 'data:image/jpeg;base64,' + data;
                    }});
                }} else {{
                    stat.innerText = 'WS: DISABLED (DEPENDENCY MISSING) | PLEASE USE /video_feed URL';
                    stat.style.color = '#FF5555';
                }}
            </script>
        </body>
        </html>
        """
        return render_template_string(html)

    def _on_connect(self):
        logger.info("[WebMirror] Handshake success from remote client.")

    def _on_control_signal(self, data):
        action = data.get("action")
        logger.info("[RemoteControl] Signal received: %s", action)

    def _video_feed(self):
        """流媒体转发逻辑 (兼容型 MJPEG)"""

        def generate():
            while self.running:
                if not self.frame_queue.empty():
                    frame = self.frame_queue.get()
                    _, jpeg = cv2.imencode(".jpg", frame)
                    yield (b"--frame\r\n" b"Content-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n")
                else:
                    time.sleep(0.01)

        return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")

    def push_frame(self, frame):
        """向 Web 端推送新帧 (双协议自适应广播)"""
        if self.frame_queue.full():
            try:
                self.frame_queue.get_nowait()
            except Exception as _e:
                logger.debug("Web mirror frame queue drop failed: %s", _e, exc_info=True)
        self.frame_queue.put(frame)

        # WebSocket 二进制广播 (仅在就绪时执行)
        if HAS_SOCKETIO and self.socketio:
            try:
                _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                b64_frame = base64.b64encode(buffer).decode("utf-8")
                self.socketio.emit("stream_frame", b64_frame, namespace="/")
            except Exception as _e:
                logger.debug("Web mirror websocket frame emit failed: %s", _e, exc_info=True)
    def run(self):
        if HAS_SOCKETIO and self.socketio:
            self.socketio.run(self.app, host=self.host, port=self.port, debug=False, use_reloader=False)
        else:
            self.app.run(host=self.host, port=self.port, debug=False, use_reloader=False)


# 全局单例
_server = None


def get_web_mirror(port: int | None = None, host: str | None = None, cfg: Any = None):
    global _server
    if _server is None:
        _server = WebMirrorServer(port=port, host=host, cfg=cfg)
        _server.start()
    return _server
