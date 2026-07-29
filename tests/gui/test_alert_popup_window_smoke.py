from pathlib import Path

from PySide6.QtGui import QPixmap

from yolov8.gui.widgets import alert_popup_window as popup_module


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _popup_values() -> dict[str, int]:
    return {
        "alert_popup.min_width": 720,
        "alert_popup.min_height": 500,
        "alert_popup.content_margin_px": 16,
        "alert_popup.layout_spacing_px": 12,
        "alert_popup.header_margin_h_px": 18,
        "alert_popup.header_margin_v_px": 11,
        "alert_popup.header_spacing_px": 14,
        "alert_popup.header_column_spacing_px": 3,
        "alert_popup.frame_preview_width": 320,
        "alert_popup.frame_preview_height": 180,
        "alert_popup.tick_interval_ms": 1500,
        "alert_popup.pulse_interval_ms": 450,
        "alert_popup.mute_accept_delay_ms": 250,
        "alert_popup.mute_minutes": 9,
        "alert_popup.beep_repeat_count": 0,
        "alert_popup.beep_frequency_hz": 660,
        "alert_popup.beep_duration_ms": 120,
    }


def test_alert_popup_uses_configured_layout_timers_and_lifecycle(qtbot, monkeypatch):
    values = _popup_values()
    monkeypatch.setattr(
        popup_module,
        "get_gui_int_default",
        lambda key: values[key],
        raising=False,
    )
    monkeypatch.setattr(popup_module.AlertPopupWindow, "_beep", lambda self: None)

    frame = QPixmap(640, 360)
    popup = popup_module.AlertPopupWindow(
        {
            "rule_name": "安全帽告警",
            "cam_id": "A-01",
            "timestamp": 1710000000,
            "matched_classes": ["person", "helmet"],
            "frame": frame,
        }
    )
    qtbot.addWidget(popup)

    assert popup.objectName() == "AlertPopupWindow"
    assert popup.minimumWidth() == 720
    assert popup.minimumHeight() == 500
    assert popup.layout().contentsMargins().left() == 16
    assert popup.layout().spacing() == 12
    assert popup._tick_timer.interval() == 1500
    assert popup._pulse_timer.interval() == 450
    assert popup._mute_accept_delay_ms == 250
    assert popup._mute_minutes == 9
    assert popup._frame_preview_size == (320, 180)
    assert popup._beep_settings == {
        "repeat_count": 0,
        "frequency_hz": 660,
        "duration_ms": 120,
    }

    assert popup._header.objectName() == "AlertPopupHeader"
    assert popup._frame_lbl.objectName() == "AlertPopupFrame"
    assert popup._btn_mute.objectName() == "AlertPopupMute"
    assert popup._btn_confirm.objectName() == "AlertPopupConfirm"
    assert popup.property("pulse") == "on"

    popup._do_pulse()
    assert popup.property("pulse") == "off"

    popup._on_mute()
    assert popup.is_muted() is True
    assert popup._btn_mute.text() == "已静音 9 分钟"
    assert not popup._btn_mute.isEnabled()

    popup.close()
    assert not popup._tick_timer.isActive()
    assert not popup._pulse_timer.isActive()


def test_alert_popup_styles_are_theme_owned():
    source = (
        PROJECT_ROOT / "yolov8" / "gui" / "widgets" / "alert_popup_window.py"
    ).read_text(encoding="utf-8")
    assert ".setStyleSheet(" not in source
    assert "#EF4444" not in source
    assert "rgba(239,68,68" not in source
    assert "start(1000)" not in source
    assert "start(600)" not in source
    assert "singleShot(300" not in source
    assert "range(3)" not in source

    for theme_name in ("command_center.qss", "command_center_light.qss"):
        qss = (
            PROJECT_ROOT / "yolov8" / "gui" / "styles" / theme_name
        ).read_text(encoding="utf-8")
        assert "QDialog#AlertPopupWindow" in qss
        assert 'QDialog#AlertPopupWindow[pulse="off"]' in qss
        assert "QFrame#AlertPopupHeader" in qss
        assert "QLabel#AlertPopupFrame" in qss
        assert "QPushButton#AlertPopupConfirm" in qss
        assert "QPushButton#AlertPopupMute" in qss
