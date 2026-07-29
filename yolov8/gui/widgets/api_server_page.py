#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""API 服务控制页面。"""

from __future__ import annotations

import logging
from typing import Optional

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QLineEdit, QWidget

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
from yolov8.gui.widgets.operation_status import (
    STATUS_ERROR,
    STATUS_SUCCESS,
    set_status_label,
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
        self._last_start_error = ""
        self._build_ui()

        self._health_timer = QTimer(self)
        self._health_timer.setInterval(
            get_gui_int_default("api_server.health_check_interval_ms")
        )
        self._health_timer.timeout.connect(self._check_health)

    def _on_start(self) -> None:
        if self._uv_thread and self._uv_thread.isRunning():
            return

        self._last_start_error = ""
        port = self._port_spin.value()
        grpc_enabled = self._grpc_chk.isChecked()
        self._config.set("api.port", port)
        self._config.set("api.grpc_enabled", grpc_enabled)
        self._config.save()

        self._log_edit.clear()
        self._bootstrap_key_edit.clear()
        self._bootstrap_key_panel.hide()
        self._btn_start.setEnabled(False)
        self._btn_stop.setEnabled(True)
        self._port_spin.setEnabled(False)
        self._grpc_chk.setEnabled(False)
        set_status_label(self._health_lbl, "等待服务健康检查...", "MutedText")

        host = str(get_gui_default("api_server.host"))
        self._uv_thread = _UvicornThread(host, port, parent=self)
        self._uv_thread.log_line.connect(self._append_log)
        self._uv_thread.bootstrap_key_ready.connect(self._on_bootstrap_key)
        self._uv_thread.started_ok.connect(self._on_started)
        self._uv_thread.error_occurred.connect(self._on_start_error)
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
        set_status_label(self._status_dot, "●", "StatusDot")
        set_status_label(self._status_lbl, "运行中", STATUS_SUCCESS)
        url = f"http://{get_gui_default('api_server.host')}:{port}"
        self._url_lbl.setText(url)
        self._health_timer.start()
        ToastNotification.show_message(
            f"API 服务已启动: {url}",
            level="OK",
        )

    def _restore_idle_controls(self) -> None:
        set_status_label(self._status_dot, "●", "StatusDotIdle")
        self._bootstrap_key_edit.clear()
        self._bootstrap_key_panel.hide()
        self._btn_start.setEnabled(True)
        self._btn_stop.setEnabled(False)
        self._port_spin.setEnabled(True)
        self._grpc_chk.setEnabled(True)
        self._health_timer.stop()

    def _on_start_error(self, error: str) -> None:
        self._last_start_error = str(error or "unknown error")
        self._restore_idle_controls()
        set_status_label(self._status_lbl, "启动失败", STATUS_ERROR)
        self._url_lbl.setText("")
        set_status_label(
            self._health_lbl,
            f"启动失败: {self._last_start_error}",
            STATUS_ERROR,
        )
        self._append_log(f"[错误] API 服务启动失败: {self._last_start_error}")
        ToastNotification.show_message(
            f"API 服务启动失败: {self._last_start_error}",
            level="ERROR",
        )

    def _on_stopped(self) -> None:
        if self._last_start_error:
            self._restore_idle_controls()
            self._last_start_error = ""
            return
        set_status_label(self._status_dot, "●", "StatusDotIdle")
        set_status_label(self._status_lbl, "已停止", "MutedText")
        self._url_lbl.setText("")
        self._health_lbl.setText("")
        self._bootstrap_key_edit.clear()
        self._bootstrap_key_panel.hide()
        self._btn_start.setEnabled(True)
        self._btn_stop.setEnabled(False)
        self._port_spin.setEnabled(True)
        self._grpc_chk.setEnabled(True)
        self._health_timer.stop()
        ToastNotification.show_message(
            "API 服务已停止。",
            level="INFO",
        )

    def _on_bootstrap_key(self, api_key: str) -> None:
        if not api_key:
            return
        self._bootstrap_key_edit.setText(api_key)
        self._bootstrap_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self._bootstrap_key_visibility_btn.setChecked(False)
        self._bootstrap_key_visibility_btn.setText("显示")
        self._bootstrap_key_panel.show()
        self._append_log(
            "[安全] 已生成临时 API 密钥，请复制保存；密钥内容不会写入日志。"
        )

    def _toggle_bootstrap_key_visibility(self, visible: bool) -> None:
        self._bootstrap_key_edit.setEchoMode(
            QLineEdit.EchoMode.Normal if visible else QLineEdit.EchoMode.Password
        )
        self._bootstrap_key_visibility_btn.setText("隐藏" if visible else "显示")

    def _copy_bootstrap_key(self) -> None:
        api_key = self._bootstrap_key_edit.text()
        if not api_key:
            return
        QApplication.clipboard().setText(api_key)
        ToastNotification.show_message(
            "临时 API 密钥已复制。",
            level="OK",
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
                    set_status_label(
                        self._health_lbl,
                        "健康检查通过: /health 可用",
                        STATUS_SUCCESS,
                    )
                    return
        except Exception:
            logger.debug("健康检查失败。", exc_info=True)

        set_status_label(self._health_lbl, "健康检查超时。", STATUS_ERROR)

    def closeEvent(self, event) -> None:
        self._health_timer.stop()
        try:
            self._on_stop()
        except Exception:
            logger.debug("API 页面关闭时停止服务失败", exc_info=True)
        super().closeEvent(event)


install_api_server_page_sections(ApiServerPage)


__all__ = ["ApiServerPage", "_GrpcThread", "_UvicornThread"]
