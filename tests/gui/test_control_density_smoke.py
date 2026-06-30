from PySide6.QtWidgets import QPushButton

from yolov8.gui.utils.qss_loader import load_stylesheet
from yolov8.gui.widgets import api_server_page as api_server_page_module
from yolov8.gui.widgets import train_page as train_page_module
from yolov8.gui.widgets import validate_page as validate_page_module


MIN_ACTION_BUTTON_HEIGHT = 32
ACTION_BUTTON_OBJECTS = {"BtnPrimary", "BtnSecondary", "BtnExportHard"}


def _show_styled_page(qtbot, qapp, page, width: int, height: int):
    qapp.setStyleSheet(load_stylesheet("command_center"))
    qtbot.addWidget(page)
    page.resize(width, height)
    page.show()
    qtbot.wait(50)
    qapp.processEvents()
    return page


def _visible_buttons(page):
    return [
        button
        for button in page.findChildren(QPushButton)
        if button.isVisibleTo(page)
    ]


def _assert_action_buttons_have_room(page):
    failures = []
    for button in _visible_buttons(page):
        if button.objectName() not in ACTION_BUTTON_OBJECTS:
            continue
        if button.height() < MIN_ACTION_BUTTON_HEIGHT:
            failures.append(
                f"{button.text() or button.objectName()}={button.width()}x{button.height()}"
            )
    assert failures == []


def test_train_page_visible_action_buttons_keep_readable_height(qtbot, qapp):
    page = _show_styled_page(qtbot, qapp, train_page_module.TrainPage(), 1440, 900)

    _assert_action_buttons_have_room(page)
    oversized_secondary_buttons = [
        f"{button.text()}={button.width()}x{button.height()}"
        for button in _visible_buttons(page)
        if button.objectName() == "BtnSecondary" and button.width() > 220
    ]
    assert oversized_secondary_buttons == []


def test_validate_page_visible_action_buttons_keep_readable_height(qtbot, qapp):
    page = _show_styled_page(qtbot, qapp, validate_page_module.ValidatePage(), 1440, 900)

    _assert_action_buttons_have_room(page)
    too_narrow_text_buttons = [
        f"{button.text()}={button.width()}x{button.height()}"
        for button in _visible_buttons(page)
        if button.text().strip() and button.width() <= 40
    ]
    assert too_narrow_text_buttons == []


def test_api_server_page_visible_action_buttons_keep_readable_height(qtbot, qapp):
    page = _show_styled_page(qtbot, qapp, api_server_page_module.ApiServerPage(), 760, 640)

    _assert_action_buttons_have_room(page)
