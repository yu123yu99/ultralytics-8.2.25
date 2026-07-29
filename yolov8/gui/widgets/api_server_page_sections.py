#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ApiServerPage 的页面布局拆分。"""

from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
)

from yolov8.gui.widgets.control_metrics import apply_action_button_metrics
from yolov8.gui.widgets.gui_defaults import (
    get_gui_bool_default,
    get_gui_default,
    get_gui_int_default,
)


def _mklbl(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("MutedText")
    return label


def _build_config_panel(self) -> QFrame:
    panel = QFrame()
    panel.setObjectName("Card")
    layout = QVBoxLayout(panel)
    layout.setSpacing(8)
    settings_row = QHBoxLayout()
    settings_row.setSpacing(12)

    settings_row.addWidget(self._mklbl("主机:"))
    self._host_lbl = QLabel(str(get_gui_default("api_server.host")))
    self._host_lbl.setObjectName("MutedText")
    settings_row.addWidget(self._host_lbl)

    settings_row.addWidget(self._mklbl("REST 端口:"))
    self._port_spin = QSpinBox()
    self._port_spin.setRange(1024, 65535)
    self._port_spin.setValue(
        int(self._config.get("api.port", get_gui_int_default("api_server.port")))
    )
    self._port_spin.setFixedWidth(80)
    settings_row.addWidget(self._port_spin)

    self._grpc_chk = QCheckBox("启用 gRPC")
    self._grpc_chk.setChecked(
        bool(
            self._config.get(
                "api.grpc_enabled", get_gui_bool_default("api_server.grpc_enabled")
            )
        )
    )
    settings_row.addWidget(self._grpc_chk)

    settings_row.addStretch()

    self._status_dot = QLabel("●")
    self._status_dot.setObjectName("StatusDotIdle")
    self._status_dot.setToolTip("当前服务状态")
    settings_row.addWidget(self._status_dot)

    self._status_lbl = QLabel("已停止")
    self._status_lbl.setObjectName("MutedText")
    self._status_lbl.setFixedWidth(70)
    settings_row.addWidget(self._status_lbl)
    layout.addLayout(settings_row)

    actions_row = QHBoxLayout()
    actions_row.setSpacing(8)
    actions_row.addStretch()

    self._btn_start = QPushButton("启动服务")
    self._btn_start.setObjectName("BtnPrimary")
    apply_action_button_metrics(self._btn_start, fixed_width=100)
    self._btn_start.clicked.connect(self._on_start)
    actions_row.addWidget(self._btn_start)

    self._btn_stop = QPushButton("停止服务")
    self._btn_stop.setObjectName("BtnSecondary")
    apply_action_button_metrics(self._btn_stop, fixed_width=100)
    self._btn_stop.setEnabled(False)
    self._btn_stop.clicked.connect(self._on_stop)
    actions_row.addWidget(self._btn_stop)
    layout.addLayout(actions_row)

    return panel


def _build_health_row(self) -> QHBoxLayout:
    row = QHBoxLayout()

    self._url_lbl = QLabel("")
    self._url_lbl.setObjectName("SectionTitle")
    row.addWidget(self._url_lbl)

    self._health_lbl = QLabel("")
    self._health_lbl.setObjectName("MutedText")
    row.addWidget(self._health_lbl, 1)

    return row


def _build_bootstrap_key_panel(self) -> QFrame:
    panel = QFrame()
    panel.setObjectName("InlinePanel")
    layout = QHBoxLayout(panel)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(8)

    label = QLabel("临时 API 密钥")
    label.setObjectName("MutedText")
    layout.addWidget(label)

    self._bootstrap_key_edit = QLineEdit()
    self._bootstrap_key_edit.setObjectName("CodeLineEdit")
    self._bootstrap_key_edit.setReadOnly(True)
    self._bootstrap_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
    layout.addWidget(self._bootstrap_key_edit, 1)

    self._bootstrap_key_visibility_btn = QPushButton("显示")
    self._bootstrap_key_visibility_btn.setObjectName("BtnSecondary")
    self._bootstrap_key_visibility_btn.setCheckable(True)
    apply_action_button_metrics(self._bootstrap_key_visibility_btn, fixed_width=64)
    self._bootstrap_key_visibility_btn.toggled.connect(
        self._toggle_bootstrap_key_visibility
    )
    layout.addWidget(self._bootstrap_key_visibility_btn)

    copy_button = QPushButton("复制密钥")
    copy_button.setObjectName("BtnSecondary")
    apply_action_button_metrics(copy_button, fixed_width=88)
    copy_button.clicked.connect(self._copy_bootstrap_key)
    layout.addWidget(copy_button)

    panel.hide()
    return panel


def _build_log_panel(self) -> QFrame:
    panel = QFrame()
    panel.setObjectName("Card")
    layout = QVBoxLayout(panel)
    layout.setContentsMargins(12, 12, 12, 12)
    layout.setSpacing(8)

    title = QLabel("服务日志")
    title.setObjectName("SectionTitle")
    layout.addWidget(title)

    self._log_edit = QTextEdit()
    self._log_edit.setReadOnly(True)
    self._log_edit.setObjectName("CodeDisplay")
    layout.addWidget(self._log_edit, 1)

    clear_row = QHBoxLayout()
    clear_row.addStretch()
    btn_clear = QPushButton("清空日志")
    btn_clear.setObjectName("BtnSecondary")
    apply_action_button_metrics(btn_clear, fixed_width=90)
    btn_clear.clicked.connect(self._log_edit.clear)
    clear_row.addWidget(btn_clear)
    layout.addLayout(clear_row)

    return panel


def _build_ui(self) -> None:
    self.setObjectName("CentralWidget")
    root = QVBoxLayout(self)
    root.setContentsMargins(14, 14, 14, 14)
    root.setSpacing(10)

    title = QLabel("API 服务控制")
    title.setObjectName("PageTitle")
    root.addWidget(title)

    root.addWidget(self._build_config_panel())
    root.addLayout(self._build_health_row())
    self._bootstrap_key_panel = self._build_bootstrap_key_panel()
    root.addWidget(self._bootstrap_key_panel)
    root.addWidget(self._build_log_panel(), 1)


def install_api_server_page_sections(page_cls) -> None:
    page_cls._mklbl = staticmethod(_mklbl)
    page_cls._build_config_panel = _build_config_panel
    page_cls._build_health_row = _build_health_row
    page_cls._build_bootstrap_key_panel = _build_bootstrap_key_panel
    page_cls._build_log_panel = _build_log_panel
    page_cls._build_ui = _build_ui


__all__ = [
    "_build_config_panel",
    "_build_bootstrap_key_panel",
    "_build_health_row",
    "_build_log_panel",
    "_build_ui",
    "install_api_server_page_sections",
]
