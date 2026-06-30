import re

from PySide6.QtWidgets import QAbstractButton, QGroupBox, QLabel, QPushButton, QTabWidget, QTextEdit

from yolov8.gui.widgets import industrial_safety_page as industrial_safety_page_module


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
        text for text in _industrial_safety_visible_texts(page) if _UNSUPPORTED_ICON_TEXT.search(text or "")
    ]

    assert texts_with_icon_glyphs == []


def test_industrial_safety_action_buttons_keep_readable_height(qtbot):
    page = industrial_safety_page_module.IndustrialSafetyPage()
    qtbot.addWidget(page)

    action_buttons = [button for button in page.findChildren(QPushButton) if button.text().strip()]

    assert action_buttons
    assert all(button.minimumHeight() >= 32 for button in action_buttons)
