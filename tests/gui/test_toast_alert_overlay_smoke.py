from pathlib import Path

from PySide6.QtWidgets import QFrame

from yolov8.gui.core import alert_overlay as alert_overlay_module
from yolov8.gui.widgets import toast_notification as toast_module


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class _LogCard:
    def __init__(self) -> None:
        self.rows: list[tuple[str, str]] = []

    def append(self, message: str, level: str) -> None:
        self.rows.append((message, level))


def test_toast_uses_configured_timing_defaults(qtbot, monkeypatch):
    values = {
        "toast.duration_ms": 2400,
        "toast.fade_in_duration_ms": 180,
        "toast.fade_out_duration_ms": 220,
        "toast.fade_out_lead_ms": 320,
        "toast.screen_margin_px": 28,
    }
    monkeypatch.setattr(
        toast_module,
        "get_gui_int_default",
        lambda key: values[key],
        raising=False,
    )

    toast = toast_module.ToastNotification(
        "模型加载完成",
        level="warn",
        duration_ms=None,
        suppress_effects=False,
    )
    qtbot.addWidget(toast)

    assert toast.property("level") == "WARN"
    assert toast._duration_ms == 2400
    assert toast._screen_margin_px == 28
    assert toast._close_timer.interval() == 2400
    assert toast._anim.duration() == 180
    assert toast._fade_timer.interval() == 2080

    toast._start_fade_out()
    assert toast._fade_out_anim.duration() == 220
    toast.close()


def test_toast_styles_are_theme_owned_and_light_readable():
    source = (
        PROJECT_ROOT / "yolov8" / "gui" / "widgets" / "toast_notification.py"
    ).read_text(encoding="utf-8")
    assert "duration_ms: int = 3000" not in source
    assert "duration_ms - 400" not in source
    assert "geometry.right() - self.width() - 20" not in source

    light_qss = (
        PROJECT_ROOT / "yolov8" / "gui" / "styles" / "command_center_light.qss"
    ).read_text(encoding="utf-8")
    toast_block = light_qss[
        light_qss.index("/* ToastNotification")
        : light_qss.index("/* ControlBar", light_qss.index("/* ToastNotification"))
    ]
    assert "#78350F" not in toast_block
    assert "#7F1D1D" not in toast_block
    assert "#FFFBEB" in toast_block
    assert "#FEE2E2" in toast_block


def test_alert_overlay_uses_config_and_qss_state(qtbot, monkeypatch):
    values = {
        "alert_overlay.threshold": 6,
        "alert_overlay.blink_interval_ms": 275,
        "alert_overlay.screenshot_cooldown_sec": 8,
        "alert_overlay.toast_duration_ms": 4100,
    }
    monkeypatch.setattr(
        alert_overlay_module,
        "get_gui_int_default",
        lambda key: values[key],
        raising=False,
    )
    messages = []
    monkeypatch.setattr(
        alert_overlay_module.ToastNotification,
        "show_message",
        staticmethod(
            lambda message, level="INFO", duration_ms=None, parent=None: messages.append(
                (message, level, duration_ms)
            )
        ),
    )

    video = QFrame()
    video.setObjectName("Card")
    qtbot.addWidget(video)
    log_card = _LogCard()
    overlay = alert_overlay_module.AlertOverlay(
        video,
        log_card,
        threshold=None,
        auto_screenshot=False,
    )

    assert overlay.threshold == 6
    assert overlay._blink_timer.interval() == 275
    assert overlay._screenshot_cooldown_sec == 8
    assert overlay._alert_toast_duration_ms == 4100

    overlay.check({"count": 6})
    assert overlay._active is True
    assert video.property("alert") == "active"
    assert messages and messages[0][1:] == ("ERROR", 4100)
    assert log_card.rows and log_card.rows[0][1] == "ERROR"

    overlay.check({"count": 1})
    assert overlay._active is False
    assert video.property("alert") == "normal"
    assert not overlay._blink_timer.isActive()


def test_alert_overlay_styles_are_theme_owned():
    source = (
        PROJECT_ROOT / "yolov8" / "gui" / "core" / "alert_overlay.py"
    ).read_text(encoding="utf-8")
    assert ".setStyleSheet(" not in source
    assert "#FF4444" not in source

    for theme_name in ("command_center.qss", "command_center_light.qss"):
        qss = (
            PROJECT_ROOT / "yolov8" / "gui" / "styles" / theme_name
        ).read_text(encoding="utf-8")
        assert 'QFrame#Card[alert="active"]' in qss
        assert 'QFrame#Card[alert="normal"]' in qss
        assert qss.rindex('QFrame#Card[alert="active"]') > qss.rindex("QFrame#Card:hover")
