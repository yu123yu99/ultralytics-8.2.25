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
    assert saved["notification.cooldown_min"] == 9.5
    assert saved["notification.template"] == "Alert {rule_name}"
    assert saved["_saved"] is True


def test_notification_hub_page_test_done_updates_status(qtbot):
    page = notification_hub_page_module.NotificationHubPage()
    qtbot.addWidget(page)

    page._on_test_done({"wxwork": True, "dingtalk": False, "smtp": None})

    assert page._btn_test.isEnabled() is True
    assert "企业微信: 正常" in page._status_lbl.text()
    assert "钉钉: 失败" in page._status_lbl.text()
    assert "邮件: 已禁用" in page._status_lbl.text()
