#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ApiServerPage 的后台服务线程。"""

from __future__ import annotations

import logging
import threading

from PySide6.QtCore import QThread, Signal

logger = logging.getLogger(__name__)


class _UvicornThread(QThread):
    """在后台运行 uvicorn，并把日志转发到界面。"""

    log_line = Signal(str)
    started_ok = Signal(int)
    bootstrap_key_ready = Signal(str)
    error_occurred = Signal(str)
    stopped = Signal()

    def __init__(self, host: str, port: int, parent=None) -> None:
        super().__init__(parent)
        self._host = host
        self._port = port
        self._server = None
        self._handlers: list[tuple[logging.Logger, logging.Handler]] = []

    def run(self) -> None:
        try:
            import uvicorn
            from yolov8.api import server as api_server_module

            class _Handler(logging.Handler):
                def __init__(self, sig: Signal) -> None:
                    super().__init__()
                    self._sig = sig

                def emit(self, record: logging.LogRecord) -> None:
                    try:
                        self._sig.emit(self.format(record))
                    except Exception:
                        logger.debug("转发 uvicorn 日志失败。", exc_info=True)

            handler = _Handler(self.log_line)
            handler.setFormatter(logging.Formatter("%(levelname)s | %(message)s"))
            for name in ("uvicorn", "uvicorn.access", "uvicorn.error"):
                target_logger = logging.getLogger(name)
                target_logger.addHandler(handler)
                self._handlers.append((target_logger, handler))

            server_app = api_server_module.app or api_server_module.create_app()
            if server_app is None:
                raise RuntimeError("API application is not available")
            runtime = getattr(getattr(server_app, "state", None), "runtime", None)
            consume_bootstrap_key = getattr(
                runtime,
                "consume_bootstrap_api_key",
                None,
            )
            if callable(consume_bootstrap_key):
                bootstrap_key = consume_bootstrap_key()
                if bootstrap_key:
                    self.bootstrap_key_ready.emit(bootstrap_key)

            config = uvicorn.Config(
                app=server_app,
                host=self._host,
                port=self._port,
                log_level="info",
            )
            self._server = uvicorn.Server(config)
            self.log_line.emit(f"API 服务启动中: http://{self._host}:{self._port}")
            self.started_ok.emit(self._port)
            self._server.run()
        except Exception as exc:
            message = str(exc)
            self.log_line.emit(f"[错误] {message}")
            self.error_occurred.emit(message)
        finally:
            for target_logger, handler in self._handlers:
                try:
                    target_logger.removeHandler(handler)
                except Exception:
                    logger.debug("移除 uvicorn 日志处理器失败。", exc_info=True)
            self._handlers.clear()
            self.stopped.emit()

    def stop_server(self) -> None:
        if self._server:
            self._server.should_exit = True


class _GrpcThread(QThread):
    """在后台运行可选 gRPC 服务。"""

    log_line = Signal(str)
    stopped = Signal()

    def __init__(self, port: int = 50051, parent=None) -> None:
        super().__init__(parent)
        self._port = port
        self._stop_event = threading.Event()

    def run(self) -> None:
        try:
            from yolov8.api.grpc_server import serve

            self.log_line.emit(f"gRPC 服务启动中，端口 {self._port}")
            serve(port=self._port, stop_event=self._stop_event)
        except Exception as exc:
            self.log_line.emit(f"gRPC [错误] {exc}")
        finally:
            self.stopped.emit()

    def stop_server(self) -> None:
        self._stop_event.set()


__all__ = [
    "_GrpcThread",
    "_UvicornThread",
]
