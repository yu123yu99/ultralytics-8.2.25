from PySide6.QtCore import Qt
from PySide6.QtGui import QPalette, QPixmap

from yolov8.gui.utils.qss_loader import load_stylesheet
from yolov8.gui.widgets.video_card import VideoCard


def test_video_card_empty_state_guides_first_run(qtbot):
    card = VideoCard()
    qtbot.addWidget(card)

    assert card._ph_title.text() == "准备好开始实时推理"
    assert card._ph_hint.text() == "选择模型和视频源后，点击右上角「开始」"
    assert [label.text() for label in card._ph_step_labels] == [
        "选择模型",
        "选择视频源",
        "开始推理",
    ]
    assert "全屏查看" in card._ph_shortcut_hint.text()
    assert card._ph_badge.text() == "READY"
    assert card._ph_panel.objectName() == "VideoEmptyPanel"


def test_video_card_icon_buttons_have_accessible_names(qtbot):
    card = VideoCard()
    qtbot.addWidget(card)

    assert card._btn_shot.accessibleName() == "保存当前帧"
    assert card._btn_full.accessibleName() == "全屏显示"


def test_video_card_placeholder_toggles_with_frame_updates(qtbot):
    card = VideoCard()
    qtbot.addWidget(card)

    frame = QPixmap(160, 90)
    frame.fill(Qt.GlobalColor.black)

    assert not card._placeholder.isHidden()
    card.update_frame(frame)
    assert card._placeholder.isHidden()
    assert not card._hud.isHidden()

    card.clear()
    assert not card._placeholder.isHidden()
    assert card._hud.isHidden()


def test_video_card_overlays_fill_display_rect(qtbot):
    card = VideoCard()
    qtbot.addWidget(card)
    card._display.resize(640, 420)
    card._sync_overlay_geometry()

    assert card._placeholder.geometry() == card._display.rect()

    frame = QPixmap(160, 90)
    frame.fill(Qt.GlobalColor.black)
    card.update_frame(frame)

    assert card._hud.geometry() == card._display.rect()


def test_video_card_light_theme_keeps_empty_title_readable(qtbot, qapp):
    previous_stylesheet = qapp.styleSheet()
    qapp.setStyleSheet(load_stylesheet("command_center_light"))
    card = None
    try:
        card = VideoCard()
        qtbot.addWidget(card)
        card.resize(640, 420)
        card.show()
        qapp.processEvents()

        title_color = card._ph_title.palette().color(QPalette.ColorRole.WindowText)
        assert title_color.lightness() > 180
    finally:
        if card is not None:
            card.close()
            qapp.processEvents()
        qapp.setStyleSheet(previous_stylesheet)
