import re

import pytest
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import (
    QAbstractButton,
    QGroupBox,
    QLabel,
    QPushButton,
    QTabWidget,
    QTextEdit,
    QWidget,
)

from yolov8.gui.widgets import industrial_safety_page as industrial_safety_page_module
from yolov8.gui.widgets import (
    industrial_safety_model_encryption_tab as encryption_tab_module,
)
from yolov8.gui.widgets import industrial_safety_opcua_tab as opcua_tab_module
from yolov8.gui.utils.qss_loader import load_stylesheet


_UNSUPPORTED_ICON_TEXT = re.compile(r"[\U0001F000-\U0001FAFF\u2600-\u27BF]")


def _industrial_safety_visible_texts(page):
    for label in page.findChildren(QLabel):
        yield label.text()
    for button in page.findChildren(QAbstractButton):
        yield button.text()
    for group in page.findChildren(QGroupBox):
        yield group.title()
    for edit in page.findChildren(QTextEdit):
        yield edit.toPlainText()
    tabs = page.findChild(QTabWidget, "IndustrialSafetyTabs")
    if tabs is not None:
        for index in range(tabs.count()):
            yield tabs.tabText(index)


def test_industrial_safety_page_uses_extracted_tabs(qtbot):
    page = industrial_safety_page_module.IndustrialSafetyPage()
    qtbot.addWidget(page)

    tabs = page.findChild(QTabWidget, "IndustrialSafetyTabs")
    assert tabs is not None
    assert tabs.count() == 5

    assert industrial_safety_page_module._SystemWatchdogTab.__module__.endswith(
        "industrial_safety_tabs"
    )
    assert industrial_safety_page_module._ThermalWatchdogTab.__module__.endswith(
        "industrial_safety_tabs"
    )
    assert industrial_safety_page_module._ModelEncryptionTab.__module__.endswith(
        "industrial_safety_tabs"
    )
    assert industrial_safety_page_module._OPCUATab.__module__.endswith(
        "industrial_safety_tabs"
    )
    assert industrial_safety_page_module._TwinStreamerTab.__module__.endswith(
        "industrial_safety_tabs"
    )


def test_industrial_safety_page_text_avoids_font_dependent_icon_glyphs(qtbot):
    page = industrial_safety_page_module.IndustrialSafetyPage()
    qtbot.addWidget(page)

    texts_with_icon_glyphs = [
        text
        for text in _industrial_safety_visible_texts(page)
        if _UNSUPPORTED_ICON_TEXT.search(text or "")
    ]

    assert texts_with_icon_glyphs == []


def test_industrial_safety_action_buttons_keep_readable_height(qtbot):
    page = industrial_safety_page_module.IndustrialSafetyPage()
    qtbot.addWidget(page)

    action_buttons = [
        button for button in page.findChildren(QPushButton) if button.text().strip()
    ]

    assert action_buttons
    assert all(button.minimumHeight() >= 32 for button in action_buttons)


def test_encryption_output_browse_uses_save_dialog(qtbot, monkeypatch):
    tab = encryption_tab_module._ModelEncryptionTab()
    qtbot.addWidget(tab)
    calls = []

    def save_dialog(*args):
        calls.append(("save", args[1]))
        return "D:/models/secured.enc", "加密模型 (*.enc)"

    def open_dialog(*args):
        calls.append(("open", args[1]))
        return "", ""

    monkeypatch.setattr(
        encryption_tab_module.QFileDialog, "getSaveFileName", save_dialog
    )
    monkeypatch.setattr(
        encryption_tab_module.QFileDialog, "getOpenFileName", open_dialog
    )

    tab._browse(tab._enc_dst, "enc")

    assert tab._enc_dst.text() == "D:/models/secured.enc"
    assert calls == [("save", "加密输出路径")]


def test_opcua_auto_reconnect_control_drives_client(qtbot, monkeypatch):
    from yolov8.core.protocols import opcua_client as client_module

    class FakeConfig:
        def __init__(self, **values):
            self.__dict__.update(values)

    class FakeClient:
        def __init__(self, endpoint):
            self.endpoint = endpoint
            self.connected = False
            self.start_calls = 0
            self.stop_calls = 0

        def connect(self):
            return False

        def disconnect(self):
            self.connected = False

        def is_connected(self):
            return self.connected

        def start_auto_reconnect(self):
            self.start_calls += 1

        def stop_auto_reconnect(self):
            self.stop_calls += 1

    monkeypatch.setattr(client_module, "OPCUAConfig", FakeConfig)
    monkeypatch.setattr(client_module, "OPCUAClient", FakeClient)

    tab = opcua_tab_module._OPCUATab()
    qtbot.addWidget(tab)
    tab._opc_reconnect_cb.setChecked(True)
    tab._on_connect()

    assert tab._client.start_calls == 1
    assert tab._opc_status_lbl.text() == "等待重连"
    assert tab._opc_status_lbl.property("statusRole") == "warning"

    tab._opc_reconnect_cb.setChecked(False)
    assert tab._client.stop_calls == 1


@pytest.mark.parametrize(
    ("theme_name", "expected_text", "expected_base"),
    [
        ("command_center", "#cbd5e1", "#0d1114"),
        ("command_center_light", "#344256", "#f6f8fb"),
    ],
)
def test_industrial_safety_logs_follow_application_theme(
    qtbot,
    qapp,
    theme_name,
    expected_text,
    expected_base,
):
    previous_stylesheet = qapp.styleSheet()
    qapp.setStyleSheet(load_stylesheet(theme_name))
    page = None
    try:
        page = industrial_safety_page_module.IndustrialSafetyPage()
        qtbot.addWidget(page)
        page.resize(1100, 820)
        page.show()
        qapp.processEvents()

        log = page.findChild(QTextEdit, "IndustrialSafetyLog")
        assert log is not None
        palette = log.palette()
        assert palette.color(QPalette.ColorRole.Text).name() == expected_text
        assert palette.color(QPalette.ColorRole.Base).name() == expected_base
        assert page.styleSheet() == ""
        assert all(widget.styleSheet() == "" for widget in page.findChildren(QWidget))
    finally:
        if page is not None:
            page.close()
            qapp.processEvents()
        qapp.setStyleSheet(previous_stylesheet)
