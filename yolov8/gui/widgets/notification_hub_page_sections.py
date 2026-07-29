#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NotificationHubPage 的页面布局拆分。"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from yolov8.gui.widgets.gui_defaults import (
    get_gui_default,
    get_gui_float_default,
    get_gui_int_default,
)
def _make_group(title: str) -> QGroupBox:
    group = QGroupBox(title)
    group.setObjectName("NotificationGroup")
    return group


def _build_ui(self) -> None:
    self.setObjectName("NotificationHubPage")
    root = QVBoxLayout(self)
    root.setContentsMargins(20, 16, 20, 16)
    root.setSpacing(0)

    title = QLabel("通知中心")
    title.setObjectName("PageTitle")
    root.addWidget(title)

    subtitle = QLabel(
        "配置告警和状态通知使用的通道。每个通道都可以独立启用。"
    )
    subtitle.setObjectName("MutedText")
    root.addWidget(subtitle)

    self._runtime_status_lbl = QLabel("")
    self._runtime_status_lbl.setObjectName("MutedText")
    root.addWidget(self._runtime_status_lbl)

    scroll = QScrollArea()
    scroll.setObjectName("NotificationScrollArea")
    scroll.setWidgetResizable(True)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    body = QWidget()
    body.setObjectName("NotificationScrollContent")
    body_layout = QVBoxLayout(body)
    body_layout.setSpacing(10)
    body_layout.setContentsMargins(0, 0, 6, 0)

    self._grp_wx = self._make_group("企业微信机器人")
    form_wx = QFormLayout(self._grp_wx)
    form_wx.setSpacing(8)
    self._wx_enabled = QCheckBox("启用企业微信通知")
    self._wx_url = QLineEdit()
    self._wx_url.setPlaceholderText(
        str(get_gui_default("notification_hub.wxwork_url_placeholder"))
    )
    form_wx.addRow("", self._wx_enabled)
    form_wx.addRow("Webhook URL:", self._wx_url)
    body_layout.addWidget(self._grp_wx)

    self._grp_dd = self._make_group("钉钉机器人")
    form_dd = QFormLayout(self._grp_dd)
    form_dd.setSpacing(8)
    self._dd_enabled = QCheckBox("启用钉钉通知")
    self._dd_url = QLineEdit()
    self._dd_url.setPlaceholderText(
        str(get_gui_default("notification_hub.dingtalk_url_placeholder"))
    )
    self._dd_mobiles = QLineEdit()
    self._dd_mobiles.setPlaceholderText("手机号用逗号分隔")
    form_dd.addRow("", self._dd_enabled)
    form_dd.addRow("Webhook URL:", self._dd_url)
    form_dd.addRow("@ 手机号:", self._dd_mobiles)
    body_layout.addWidget(self._grp_dd)

    self._grp_smtp = self._make_group("SMTP 邮件")
    form_smtp = QFormLayout(self._grp_smtp)
    form_smtp.setSpacing(8)
    self._smtp_enabled = QCheckBox("启用邮件通知")
    self._smtp_host = QLineEdit()
    self._smtp_host.setPlaceholderText(str(get_gui_default("notification_hub.smtp_host_placeholder")))
    self._smtp_port = QSpinBox()
    self._smtp_port.setRange(1, 65535)
    self._smtp_port.setValue(get_gui_int_default("notification_hub.smtp_port"))
    self._smtp_security = QComboBox()
    self._smtp_security.addItem("SSL/TLS", userData="ssl")
    self._smtp_security.addItem("STARTTLS", userData="starttls")
    self._smtp_security.addItem("无加密（内网中继）", userData="plain")
    self._smtp_auth_enabled = QCheckBox("需要 SMTP 身份认证")
    self._smtp_auth_enabled.setChecked(True)
    self._smtp_verify_tls = QCheckBox("验证 TLS 服务器证书")
    self._smtp_verify_tls.setChecked(True)
    self._smtp_timeout = QDoubleSpinBox()
    self._smtp_timeout.setRange(0.1, 120.0)
    self._smtp_timeout.setDecimals(1)
    self._smtp_timeout.setSuffix(" s")
    self._smtp_timeout.setValue(
        get_gui_float_default("notification_hub.smtp.timeout_sec")
    )
    self._smtp_user = QLineEdit()
    self._smtp_user.setPlaceholderText(str(get_gui_default("notification_hub.smtp_user_placeholder")))
    self._smtp_pass = QLineEdit()
    self._smtp_pass.setEchoMode(QLineEdit.EchoMode.Password)
    self._smtp_pass.setPlaceholderText("SMTP 授权码")
    self._smtp_auth_enabled.toggled.connect(self._smtp_pass.setEnabled)
    self._smtp_security.currentIndexChanged.connect(
        lambda _index: self._smtp_verify_tls.setEnabled(
            self._smtp_security.currentData() != "plain"
        )
    )
    self._smtp_to = QLineEdit()
    self._smtp_to.setPlaceholderText(str(get_gui_default("notification_hub.smtp_to_placeholder")))
    form_smtp.addRow("", self._smtp_enabled)
    form_smtp.addRow("SMTP 主机:", self._smtp_host)
    form_smtp.addRow("端口:", self._smtp_port)
    form_smtp.addRow("传输安全:", self._smtp_security)
    form_smtp.addRow("连接超时:", self._smtp_timeout)
    form_smtp.addRow("", self._smtp_auth_enabled)
    form_smtp.addRow("", self._smtp_verify_tls)
    form_smtp.addRow("发件人 / 用户名:", self._smtp_user)
    form_smtp.addRow("密码:", self._smtp_pass)
    form_smtp.addRow("收件人:", self._smtp_to)
    body_layout.addWidget(self._grp_smtp)

    self._grp_gen = self._make_group("通用设置")
    form_general = QFormLayout(self._grp_gen)
    form_general.setSpacing(8)
    self._cooldown = QDoubleSpinBox()
    self._cooldown.setRange(0.1, 1440.0)
    self._cooldown.setDecimals(1)
    self._cooldown.setSuffix(" min")
    self._cooldown.setValue(get_gui_float_default("notification_hub.cooldown_min"))
    self._cooldown.setToolTip(
        "同一规则在冷却窗口内不会重复发送通知。"
    )
    self._template = QTextEdit()
    self._template.setFixedHeight(110)
    self._template.setPlaceholderText(
        "消息模板变量: {rule_name} {triggered_at} "
        "{matched_classes} {clip_path}"
    )
    form_general.addRow("冷却时间:", self._cooldown)
    form_general.addRow("消息模板:", self._template)
    body_layout.addWidget(self._grp_gen)

    body_layout.addStretch()
    scroll.setWidget(body)
    root.addWidget(scroll, 1)

    separator = QFrame()
    separator.setFrameShape(QFrame.Shape.HLine)
    separator.setObjectName("SeparatorLine")
    root.addWidget(separator)

    self._status_lbl = QLabel("")
    self._status_lbl.setObjectName("MutedText")

    btn_row = QHBoxLayout()
    btn_row.setContentsMargins(0, 10, 0, 0)
    btn_row.addWidget(self._status_lbl, 1)

    self._btn_test = QPushButton("发送测试")
    self._btn_test.setObjectName("BtnSecondary")
    self._btn_test.setCursor(Qt.CursorShape.PointingHandCursor)
    self._btn_test.setFixedHeight(32)
    self._btn_test.clicked.connect(self._on_test_send)

    self._btn_reset = QPushButton("重新加载")
    self._btn_reset.setObjectName("BtnSecondary")
    self._btn_reset.setCursor(Qt.CursorShape.PointingHandCursor)
    self._btn_reset.setFixedHeight(32)
    self._btn_reset.clicked.connect(self._load_values)

    self._btn_save = QPushButton("保存配置")
    self._btn_save.setObjectName("BtnPrimary")
    self._btn_save.setCursor(Qt.CursorShape.PointingHandCursor)
    self._btn_save.setFixedHeight(32)
    self._btn_save.clicked.connect(self._save_values)

    btn_row.addWidget(self._btn_test)
    btn_row.addSpacing(6)
    btn_row.addWidget(self._btn_reset)
    btn_row.addSpacing(6)
    btn_row.addWidget(self._btn_save)
    root.addLayout(btn_row)


def install_notification_hub_page_sections(page_cls) -> None:
    page_cls._build_ui = _build_ui
    page_cls._make_group = staticmethod(_make_group)


__all__ = ["_build_ui", "_make_group", "install_notification_hub_page_sections"]
