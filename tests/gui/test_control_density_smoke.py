from PySide6.QtWidgets import QPushButton, QVBoxLayout, QWidget
import pytest

from yolov8.gui.dialogs.dataset_factory_dialog import DatasetFactoryDialog
from yolov8.gui.utils.qss_loader import load_stylesheet
from yolov8.gui.widgets import alert_rule_page as alert_rule_page_module
from yolov8.gui.widgets import api_server_page as api_server_page_module
from yolov8.gui.widgets import dataset_mix_page as dataset_mix_page_module
from yolov8.gui.widgets import export_page as export_page_module
from yolov8.gui.widgets import multi_cam_page as multi_cam_page_module
from yolov8.gui.widgets import protocol_hub_page as protocol_hub_page_module
from yolov8.gui.widgets import radar_3d_page as radar_3d_page_module
from yolov8.gui.widgets import rtsp_manager_page as rtsp_manager_page_module
from yolov8.gui.widgets import track_page as track_page_module
from yolov8.gui.widgets import train_page as train_page_module
from yolov8.gui.widgets import validate_page as validate_page_module
from yolov8.gui.widgets import vlm_page as vlm_page_module
from yolov8.gui.widgets.alert_rule_dialog import _RuleEditDialog
from yolov8.gui.widgets.class_filter_card import ClassFilterCard
from yolov8.gui.widgets.control_bar import ControlBar
from yolov8.gui.widgets.nav_bar import NavBar
from yolov8.gui.widgets.shortcut_panel import ShortcutPanel
from yolov8.gui.widgets.video_card import VideoCard


MIN_ACTION_BUTTON_HEIGHT = 32
ACTION_BUTTON_OBJECTS = {"BtnPrimary", "BtnSecondary", "BtnExportHard"}
ICON_TEXT_BUTTON_OBJECTS = {"NavToggleBtn", "ShortcutPanelCloseBtn"}


@pytest.fixture(autouse=True)
def _restore_application_stylesheet(qapp):
    previous_stylesheet = qapp.styleSheet()
    yield
    qapp.setStyleSheet(previous_stylesheet)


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
        button for button in page.findChildren(QPushButton) if button.isVisibleTo(page)
    ]


def _button_label(button):
    return (
        button.text().strip()
        or button.objectName()
        or button.toolTip()
        or button.__class__.__name__
    )


def _assert_no_explicit_low_button_height_caps(page):
    failures = []
    for button in page.findChildren(QPushButton):
        if button.maximumHeight() < MIN_ACTION_BUTTON_HEIGHT:
            failures.append(
                f"{_button_label(button)}={button.width()}x{button.height()} "
                f"maxH={button.maximumHeight()}"
            )
    assert failures == []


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
        if button.objectName() in ICON_TEXT_BUTTON_OBJECTS:
            if (
                button.height() < MIN_ACTION_BUTTON_HEIGHT
                or button.width() < MIN_ACTION_BUTTON_HEIGHT
            ):
                failures.append(
                    f"{_button_label(button)}={button.width()}x{button.height()} "
                    f"maxH={button.maximumHeight()}"
                )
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
    page = _show_styled_page(
        qtbot, qapp, validate_page_module.ValidatePage(), 1440, 900
    )

    _assert_action_buttons_have_room(page)
    too_narrow_text_buttons = [
        f"{button.text()}={button.width()}x{button.height()}"
        for button in _visible_buttons(page)
        if button.text().strip() and button.width() <= 40
    ]
    assert too_narrow_text_buttons == []


def test_api_server_page_visible_action_buttons_keep_readable_height(qtbot, qapp):
    page = _show_styled_page(
        qtbot, qapp, api_server_page_module.ApiServerPage(), 760, 640
    )

    assert page.width() == 760
    assert page.minimumSizeHint().width() <= 760
    _assert_action_buttons_have_room(page)


def test_export_track_and_multi_cam_buttons_are_not_capped_below_readable_height(
    qtbot, qapp
):
    pages = [
        _show_styled_page(qtbot, qapp, export_page_module.ExportPage(), 1000, 760),
        _show_styled_page(qtbot, qapp, track_page_module.TrackPage(), 1000, 760),
        _show_styled_page(qtbot, qapp, multi_cam_page_module.MultiCamPage(), 1100, 760),
    ]

    for page in pages:
        _assert_visible_text_buttons_are_comfortable(page)


def test_dataset_mix_page_buttons_keep_comfortable_touch_targets(qtbot, qapp):
    page = _show_styled_page(
        qtbot, qapp, dataset_mix_page_module.DatasetMixPage(), 1100, 860
    )

    _assert_visible_text_buttons_are_comfortable(page)


def test_vlm_page_buttons_keep_comfortable_touch_targets(qtbot, qapp):
    page = _show_styled_page(qtbot, qapp, vlm_page_module.VLMPage(), 1100, 760)

    _assert_visible_text_buttons_are_comfortable(page)


def test_core_utility_controls_do_not_cap_buttons_below_touch_target(qtbot, qapp):
    host = QWidget()
    layout = QVBoxLayout(host)
    widgets = [
        ClassFilterCard(),
        ControlBar(),
        VideoCard(),
        NavBar(),
    ]
    for widget in widgets:
        layout.addWidget(widget)
    shortcut_panel = ShortcutPanel(host)

    page = _show_styled_page(qtbot, qapp, host, 1200, 980)
    shortcut_panel.show_panel()
    qapp.processEvents()

    for widget in widgets + [shortcut_panel]:
        _assert_no_explicit_low_button_height_caps(widget)
    _assert_visible_text_buttons_are_comfortable(page)


def test_dataset_factory_and_alert_rule_dialogs_do_not_cap_buttons_below_touch_target(
    qtbot, qapp
):
    dialogs = [
        _show_styled_page(qtbot, qapp, DatasetFactoryDialog(), 720, 680),
        _show_styled_page(qtbot, qapp, _RuleEditDialog(), 760, 720),
    ]

    for dialog in dialogs:
        _assert_no_explicit_low_button_height_caps(dialog)
        _assert_visible_text_buttons_are_comfortable(dialog)


def test_alert_rule_page_panel_buttons_keep_comfortable_touch_targets(
    qtbot, qapp, monkeypatch
):
    monkeypatch.setattr(
        alert_rule_page_module.AlertRulePage, "_init_engine", lambda self: None
    )
    page = _show_styled_page(
        qtbot, qapp, alert_rule_page_module.AlertRulePage(), 1280, 860
    )

    _assert_visible_text_buttons_are_comfortable(page)


@pytest.mark.parametrize(
    "page_factory",
    [
        protocol_hub_page_module.ProtocolHubPage,
        radar_3d_page_module.Radar3DPage,
        rtsp_manager_page_module.RTSPManagerPage,
    ],
)
def test_industrial_access_pages_keep_toolbar_buttons_comfortable(
    qtbot, qapp, page_factory
):
    page = _show_styled_page(qtbot, qapp, page_factory(), 1280, 860)

    _assert_visible_text_buttons_are_comfortable(page)
