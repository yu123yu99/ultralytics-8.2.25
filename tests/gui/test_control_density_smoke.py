from PySide6.QtWidgets import QPushButton

from yolov8.gui.utils.qss_loader import load_stylesheet
from yolov8.gui.widgets import api_server_page as api_server_page_module
from yolov8.gui.widgets import dataset_mix_page as dataset_mix_page_module
from yolov8.gui.widgets import export_page as export_page_module
from yolov8.gui.widgets import multi_cam_page as multi_cam_page_module
from yolov8.gui.widgets import track_page as track_page_module
from yolov8.gui.widgets import train_page as train_page_module
from yolov8.gui.widgets import validate_page as validate_page_module
from yolov8.gui.widgets import vlm_page as vlm_page_module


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


def _assert_visible_text_buttons_are_comfortable(page):
    failures = []
    for button in _visible_buttons(page):
        if not button.text().strip():
            continue
        if (
            button.height() < MIN_ACTION_BUTTON_HEIGHT
            or button.maximumHeight() < MIN_ACTION_BUTTON_HEIGHT
            or button.width() < 44
        ):
            failures.append(
                f"{button.text()}={button.width()}x{button.height()} maxH={button.maximumHeight()}"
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


def test_export_track_and_multi_cam_buttons_are_not_capped_below_readable_height(qtbot, qapp):
    pages = [
        _show_styled_page(qtbot, qapp, export_page_module.ExportPage(), 1000, 760),
        _show_styled_page(qtbot, qapp, track_page_module.TrackPage(), 1000, 760),
        _show_styled_page(qtbot, qapp, multi_cam_page_module.MultiCamPage(), 1100, 760),
    ]

    for page in pages:
        _assert_visible_text_buttons_are_comfortable(page)


def test_dataset_mix_page_buttons_keep_comfortable_touch_targets(qtbot, qapp):
    page = _show_styled_page(qtbot, qapp, dataset_mix_page_module.DatasetMixPage(), 1100, 860)

    _assert_visible_text_buttons_are_comfortable(page)


def test_vlm_page_buttons_keep_comfortable_touch_targets(qtbot, qapp):
    page = _show_styled_page(qtbot, qapp, vlm_page_module.VLMPage(), 1100, 760)

    _assert_visible_text_buttons_are_comfortable(page)
