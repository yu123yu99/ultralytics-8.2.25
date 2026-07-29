from PySide6.QtWidgets import QFrame, QGroupBox, QLabel, QScrollArea

from yolov8.gui.widgets import notification_hub_page as notification_hub_page_module
from yolov8.gui.widgets.gui_defaults import (
    get_gui_default,
    get_gui_float_default,
    get_gui_int_default,
)


def test_notification_hub_page_uses_extracted_helpers_and_sections(qtbot):
    page = notification_hub_page_module.NotificationHubPage()
    qtbot.addWidget(page)

    assert page is not None
    assert notification_hub_page_module._TestSendThread.__module__.endswith(
        "notification_hub_page_helpers"
    )
    assert page._smtp_port.value() == get_gui_int_default("notification_hub.smtp_port")
    assert page._smtp_security.currentData() == "ssl"
    assert page._smtp_auth_enabled.isChecked() is True
    assert page._smtp_verify_tls.isChecked() is True
    assert page._smtp_timeout.value() == get_gui_float_default(
        "notification_hub.smtp.timeout_sec"
    )
    assert page._cooldown.value() == get_gui_float_default("notification_hub.cooldown_min")
    assert page._wx_url.placeholderText() == str(
        get_gui_default("notification_hub.wxwork_url_placeholder")
    )
    assert page._dd_url.placeholderText() == str(
        get_gui_default("notification_hub.dingtalk_url_placeholder")
    )
    assert page._smtp_host.placeholderText() == str(
        get_gui_default("notification_hub.smtp_host_placeholder")
    )
    assert page._build_ui.__module__.endswith("notification_hub_page_sections")
    assert page._make_group.__module__.endswith("notification_hub_page_sections")
    assert page._btn_save.text() == "保存配置"
    assert page._btn_test.text() == "发送测试"
    assert page.objectName() == "NotificationHubPage"
    assert page.styleSheet() == ""
    assert page.findChild(QScrollArea, "NotificationScrollArea") is not None
    assert page.findChild(QFrame, "SeparatorLine") is not None

    groups = page.findChildren(QGroupBox)
    assert len(groups) == 4
    for group in groups:
        assert group.objectName() == "NotificationGroup"
        assert group.styleSheet() == ""
    for label in page.findChildren(QLabel):
        assert label.styleSheet() == ""


def test_notification_hub_page_save_values_updates_config(qtbot, monkeypatch):
    page = notification_hub_page_module.NotificationHubPage()
    qtbot.addWidget(page)

    saved = {}
    monkeypatch.setattr(page._config, "set", lambda key, value: saved.__setitem__(key, value))
    monkeypatch.setattr(page._config, "save", lambda: saved.__setitem__("_saved", True))

    page._wx_enabled.setChecked(True)
    page._wx_url.setText("https://wx.example")
    page._dd_enabled.setChecked(True)
    page._dd_url.setText("https://dd.example")
    page._dd_mobiles.setText("13800000000")
    page._smtp_enabled.setChecked(True)
    page._smtp_host.setText("smtp.example.com")
    page._smtp_port.setValue(587)
    page._smtp_security.setCurrentIndex(page._smtp_security.findData("starttls"))
    page._smtp_auth_enabled.setChecked(False)
    page._smtp_verify_tls.setChecked(False)
    page._smtp_timeout.setValue(3.5)
    page._smtp_user.setText("sender@example.com")
    page._smtp_pass.setText("secret")
    page._smtp_to.setText("receiver@example.com")
    page._cooldown.setValue(9.5)
    page._template.setPlainText("Alert {rule_name}")

    page._save_values()

    assert saved["notification.wxwork.enabled"] is True
    assert saved["notification.wxwork.webhook_url"] == "https://wx.example"
    assert saved["notification.dingtalk.at_mobiles"] == "13800000000"
    assert saved["notification.smtp.port"] == 587
    assert saved["notification.smtp.security"] == "starttls"
    assert saved["notification.smtp.auth_enabled"] is False
    assert saved["notification.smtp.verify_tls"] is False
    assert saved["notification.smtp.timeout_sec"] == 3.5
    assert saved["notification.cooldown_min"] == 9.5
    assert saved["notification.template"] == "Alert {rule_name}"
    assert saved["_saved"] is True


def test_notification_hub_page_load_values_failure_reports_error(qtbot, monkeypatch):
    page = notification_hub_page_module.NotificationHubPage()
    qtbot.addWidget(page)

    def fail_get(*_args, **_kwargs):
        raise OSError("config file locked")

    monkeypatch.setattr(page._config, "get", fail_get)

    page._load_values()

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "配置加载失败" in page._status_lbl.text()
    assert "config file locked" in page._status_lbl.text()


def test_notification_hub_page_test_done_updates_status(qtbot):
    page = notification_hub_page_module.NotificationHubPage()
    qtbot.addWidget(page)

    page._on_test_done({"wxwork": True, "dingtalk": False, "smtp": None})

    assert page._btn_test.isEnabled() is True
    assert "企业微信: 正常" in page._status_lbl.text()
    assert "钉钉: 失败" in page._status_lbl.text()
    assert "邮件: 已禁用" in page._status_lbl.text()
    assert page._status_lbl.objectName() == "StatusWarningLabel"
    assert page._status_lbl.styleSheet() == ""


def test_notification_hub_page_test_send_handles_save_failure(qtbot, monkeypatch):
    page = notification_hub_page_module.NotificationHubPage()
    qtbot.addWidget(page)

    def fail_save():
        raise OSError("disk locked")

    monkeypatch.setattr(page._config, "save", fail_save)

    page._on_test_send()

    assert page._btn_test.isEnabled() is True
    assert "disk locked" in page._status_lbl.text()
    assert page._status_lbl.objectName() == "StatusErrorLabel"


def test_notification_hub_page_displays_live_dispatcher_state(qtbot, monkeypatch):
    from yolov8.core.notification_hub import NotificationHub

    page = notification_hub_page_module.NotificationHubPage()
    qtbot.addWidget(page)

    class _Hub:
        @staticmethod
        def get_delivery_stats():
            return {
                "pending_tasks": 3,
                "active_tasks": 1,
                "queued_tasks": 2,
                "completed_tasks": 7,
                "failed_tasks": 1,
                "rejected_tasks": 2,
                "last_error": "",
                "closed": False,
            }

    monkeypatch.setattr(NotificationHub, "existing_instance", lambda: _Hub())

    page._refresh_runtime_status()

    assert "处理中 1" in page._runtime_status_lbl.text()
    assert "等待 2" in page._runtime_status_lbl.text()
    assert "失败 1" in page._runtime_status_lbl.text()
    assert page._runtime_status_lbl.objectName() == "StatusWarningLabel"


def test_notification_test_thread_keeps_page_config(qtbot):
    page = notification_hub_page_module.NotificationHubPage()
    qtbot.addWidget(page)

    thread = notification_hub_page_module._TestSendThread(page._config, page)

    assert thread._config is page._config
