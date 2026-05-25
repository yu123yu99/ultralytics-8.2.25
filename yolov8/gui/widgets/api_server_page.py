#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""API 服务控制页面。"""
from __future__ import annotations

import logging
from typing import Optional

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QWidget

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.widgets.api_server_page_helpers import _GrpcThread, _UvicornThread
from yolov8.gui.widgets.api_server_page_sections import (
    install_api_server_page_sections,
)
from yolov8.gui.widgets.gui_defaults import (
    get_gui_default,
    get_gui_float_default,
    get_gui_int_default,
)
from yolov8.gui.widgets.toast_notification import ToastNotification

logger = logging.getLogger(__name__)


class ApiServerPage(QWidget):
    """用于控制 FastAPI 服务及可选 gRPC 附加服务的页面。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._config = GUIConfigManager()
        self._uv_thread: Optional[_UvicornThread] = None
        self._grpc_thread: Optional[_GrpcThread] = None
        self._build_ui()

        self._health_timer = QTimer(self)
        self._health_timer.setInterval(get_gui_int_default("api_server.health_check_interval_ms"))
        self._health_timer.timeout.connect(self._check_health)

    def _on_start(self) -> None:
        if self._uv_thread and self._uv_thread.isRunning():
            return

        port = self._port_spin.value()
        grpc_enabled = self._grpc_chk.isChecked()
        self._config.set("api.port", port)
        self._config.set("api.grpc_enabled", grpc_enabled)
        self._config.save()

        self._log_edit.clear()
        self._btn_start.setEnabled(False)
        self._btn_stop.setEnabled(True)
        self._port_spin.setEnabled(False)
        self._grpc_chk.setEnabled(False)
        self._health_lbl.setText("等待服务健康检查...")
        self._health_lbl.setStyleSheet("color:#6B7280; font-size:11px;")

        host = str(get_gui_default("api_server.host"))
        self._uv_thread = _UvicornThread(host, port, parent=self)
        self._uv_thread.log_line.connect(self._append_log)
        self._uv_thread.started_ok.connect(self._on_started)
        self._uv_thread.stopped.connect(self._on_stopped)
        self._uv_thread.start()

        if grpc_enabled:
            self._grpc_thread = _GrpcThread(parent=self)
            self._grpc_thread.log_line.connect(self._append_log)
            self._grpc_thread.stopped.connect(
                lambda: self._append_log("[gRPC] 已停止。")
            )
            self._grpc_thread.start()

    def _on_stop(self) -> None:
        if self._uv_thread:
            self._uv_thread.stop_server()
        if self._grpc_thread:
            self._grpc_thread.stop_server()
        self._health_timer.stop()

    def _on_started(self, port: int) -> None:
        self._status_dot.setStyleSheet("color:#10B981; font-size:16px;")
        self._status_lbl.setText("运行中")
        url = f"http://{get_gui_default('api_server.host')}:{port}"
        self._url_lbl.setText(url)
        self._health_timer.start()
        ToastNotification.show_message(
            f"API 服务已启动: {url}",
            level="OK",
        )

    def _on_stopped(self) -> None:
        self._status_dot.setStyleSheet("color:#374151; font-size:16px;")
        self._status_lbl.setText("已停止")
        self._url_lbl.setText("")
        self._health_lbl.setText("")
        self._btn_start.setEnabled(True)
        self._btn_stop.setEnabled(False)
        self._port_spin.setEnabled(True)
        self._grpc_chk.setEnabled(True)
        self._health_timer.stop()
        ToastNotification.show_message(
            "API 服务已停止。",
            level="INFO",
        )

    def _append_log(self, line: str) -> None:
        self._log_edit.append(line)
        scroll_bar = self._log_edit.verticalScrollBar()
        scroll_bar.setValue(scroll_bar.maximum())

    def _check_health(self) -> None:
        """检查 REST ``/health`` 接口并更新界面状态。"""
        try:
            import urllib.request

            port = self._port_spin.value()
            with urllib.request.urlopen(
                f"http://{get_gui_default('api_server.host')}:{port}/health",
                timeout=get_gui_float_default("api_server.health_timeout_sec"),
            ) as response:
                if response.status == 200:
                    self._health_lbl.setText("健康检查通过: /health 可用")
                    self._health_lbl.setStyleSheet("color:#10B981; font-size:11px;")
                    return
        except Exception:
            logger.debug("健康检查失败。", exc_info=True)

        self._health_lbl.setText("健康检查超时。")
        self._health_lbl.setStyleSheet("color:#EF4444; font-size:11px;")


    def closeEvent(self, event) -> None:
        self._health_timer.stop()
        try:
            self._on_stop()
        except Exception:
            logger.debug("API 页面关闭时停止服务失败", exc_info=True)
        super().closeEvent(event)


install_api_server_page_sections(ApiServerPage)


__all__ = ["ApiServerPage", "_GrpcThread", "_UvicornThread"]
