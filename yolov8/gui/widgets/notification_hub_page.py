#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""通知中心页面，运行逻辑与 UI 装配分离。"""
from __future__ import annotations

import logging
from typing import Optional

from PySide6.QtWidgets import QWidget

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.widgets.notification_hub_page_helpers import (
    _ERROR,
    _MUTED,
    _SUCCESS,
    _TestSendThread,
    _WARN,
)
from yolov8.gui.widgets.notification_hub_page_sections import (
    install_notification_hub_page_sections,
)
from yolov8.gui.widgets.gui_defaults import get_gui_float_default, get_gui_int_default

logger = logging.getLogger(__name__)

_STATUS_OBJECT_NAMES = {
    _MUTED: "MutedText",
    _SUCCESS: "StatusSuccessLabel",
    _WARN: "StatusWarningLabel",
    _ERROR: "StatusErrorLabel",
}


class NotificationHubPage(QWidget):
    """通知通道配置页面。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._config = GUIConfigManager()
        self._test_thread: Optional[_TestSendThread] = None
        self._build_ui()
        self._load_values()

    def _set_status(self, msg: str, color: str = _MUTED) -> None:
        self._status_lbl.setText(msg)
        self._status_lbl.setStyleSheet("")
        self._status_lbl.setObjectName(_STATUS_OBJECT_NAMES.get(color, "MutedText"))
        self._status_lbl.style().unpolish(self._status_lbl)
        self._status_lbl.style().polish(self._status_lbl)

    def _load_values(self) -> bool:
        config = self._config
        try:
            self._wx_enabled.setChecked(bool(config.get("notification.wxwork.enabled", False)))
            self._wx_url.setText(str(config.get("notification.wxwork.webhook_url", "")))

            self._dd_enabled.setChecked(bool(config.get("notification.dingtalk.enabled", False)))
            self._dd_url.setText(str(config.get("notification.dingtalk.webhook_url", "")))
            self._dd_mobiles.setText(str(config.get("notification.dingtalk.at_mobiles", "")))

            self._smtp_enabled.setChecked(bool(config.get("notification.smtp.enabled", False)))
            self._smtp_host.setText(str(config.get("notification.smtp.host", "")))
            self._smtp_port.setValue(
                int(config.get("notification.smtp.port", get_gui_int_default("notification_hub.smtp_port")))
            )
            smtp_security = str(
                config.get(
                    "notification.smtp.security",
                    "ssl",
                )
                or "ssl"
            ).strip().lower()
            security_index = self._smtp_security.findData(smtp_security)
            self._smtp_security.setCurrentIndex(max(security_index, 0))
            self._smtp_auth_enabled.setChecked(
                bool(config.get("notification.smtp.auth_enabled", True))
            )
            self._smtp_verify_tls.setChecked(
                bool(config.get("notification.smtp.verify_tls", True))
            )
            self._smtp_timeout.setValue(
                float(
                    config.get(
                        "notification.smtp.timeout_sec",
                        get_gui_float_default("notification_hub.smtp.timeout_sec"),
                    )
                )
            )
            self._smtp_user.setText(str(config.get("notification.smtp.username", "")))
            self._smtp_pass.setText(str(config.get("notification.smtp.password", "")))
            self._smtp_to.setText(str(config.get("notification.smtp.to", "")))

            self._cooldown.setValue(
                float(config.get("notification.cooldown_min", get_gui_float_default("notification_hub.cooldown_min")))
            )
            template = config.get("notification.template", "")
            self._template.setPlainText(str(template) if template else "")
        except Exception as exc:
            logger.error("[NotifPage] notification config load failed: %s", exc, exc_info=True)
            self._set_status(f"配置加载失败: {exc}", _ERROR)
            return False
        return True

    def _save_values(self) -> bool:
        config = self._config
        try:
            config.set("notification.wxwork.enabled", self._wx_enabled.isChecked())
            config.set("notification.wxwork.webhook_url", self._wx_url.text().strip())
            config.set("notification.dingtalk.enabled", self._dd_enabled.isChecked())
            config.set("notification.dingtalk.webhook_url", self._dd_url.text().strip())
            config.set("notification.dingtalk.at_mobiles", self._dd_mobiles.text().strip())
            config.set("notification.smtp.enabled", self._smtp_enabled.isChecked())
            config.set("notification.smtp.host", self._smtp_host.text().strip())
            config.set("notification.smtp.port", self._smtp_port.value())
            config.set(
                "notification.smtp.security",
                str(self._smtp_security.currentData() or "ssl"),
            )
            config.set(
                "notification.smtp.auth_enabled",
                self._smtp_auth_enabled.isChecked(),
            )
            config.set(
                "notification.smtp.verify_tls",
                self._smtp_verify_tls.isChecked(),
            )
            config.set("notification.smtp.timeout_sec", self._smtp_timeout.value())
            config.set("notification.smtp.username", self._smtp_user.text().strip())
            config.set("notification.smtp.password", self._smtp_pass.text().strip())
            config.set("notification.smtp.to", self._smtp_to.text().strip())
            config.set("notification.cooldown_min", self._cooldown.value())
            config.set("notification.template", self._template.toPlainText().strip())
            config.save()
        except Exception as exc:
            logger.error("[NotifPage] notification config save failed: %s", exc, exc_info=True)
            self._set_status(f"配置保存失败: {exc}", _ERROR)
            return False
        self._set_status("配置已保存", _SUCCESS)
        logger.info("[NotifPage] notification config saved")
        return True

    def _on_test_send(self) -> None:
        if not self._save_values():
            self._btn_test.setEnabled(True)
            return
        self._btn_test.setEnabled(False)
        self._set_status("正在发送测试通知...", _WARN)

        self._test_thread = _TestSendThread(self)
        self._test_thread.result_ready.connect(self._on_test_done)
        self._test_thread.start()

    def _on_test_done(self, results: dict) -> None:
        self._btn_test.setEnabled(True)
        if "error" in results:
            self._set_status(f"发送失败: {results['error']}", _ERROR)
            return

        parts = []
        color = _SUCCESS
        for channel, ok in results.items():
            channel_name = self._display_channel(channel)
            if ok is None:
                parts.append(f"{channel_name}: 已禁用")
            elif ok:
                parts.append(f"{channel_name}: 正常")
            else:
                parts.append(f"{channel_name}: 失败")
                color = _WARN

        if all(value is None for value in results.values()):
            self._set_status(
                "所有通知通道均已禁用，请至少启用一个通道。",
                _WARN,
            )
        else:
            self._set_status(" | ".join(parts), color)
        logger.info("[NotifPage] test send results: %s", results)

    @staticmethod
    def _display_channel(channel: str) -> str:
        mapping = {
            "wxwork": "企业微信",
            "wecom": "企业微信",
            "dingtalk": "钉钉",
            "smtp": "邮件",
            "email": "邮件",
        }
        return mapping.get(str(channel).lower(), str(channel))


install_notification_hub_page_sections(NotificationHubPage)


__all__ = ["NotificationHubPage"]
