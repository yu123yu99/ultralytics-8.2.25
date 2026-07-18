from pathlib import Path

from PySide6.QtWidgets import QSystemTrayIcon, QWidget

from yolov8.gui.utils.tray_manager import TrayManager


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class _LightTrayConfig:
    _VALUES = {
        "gui.tray.light.icon_background": "#F3F4F6",
        "gui.tray.light.icon_foreground": "#0066CC",
        "gui.defaults.tray.notification_duration_ms": 2400,
    }

    def get_theme(self):
        return "light"

    def get(self, key, default=None):
        return self._VALUES.get(key, default)


def test_tray_manager_does_not_hide_window_when_tray_is_unavailable(qtbot, monkeypatch):
    monkeypatch.setattr(QSystemTrayIcon, "isSystemTrayAvailable", staticmethod(lambda: False))
    manager = TrayManager(config=_LightTrayConfig())
    window = QWidget()
    qtbot.addWidget(window)
    window.show()

    assert manager.hide_to_tray(window) is False
    assert window.isVisible()
    manager.shutdown()


def test_tray_menu_and_icon_use_configured_theme_roles(monkeypatch):
    monkeypatch.setattr(QSystemTrayIcon, "isSystemTrayAvailable", staticmethod(lambda: False))
    manager = TrayManager(config=_LightTrayConfig())
    manager._build_menu()

    assert manager._icon_palette == {
        "background": "#F3F4F6",
        "foreground": "#0066CC",
    }
    assert manager._notification_duration_ms == 2400
    assert not manager._make_icon().isNull()
    assert manager._menu is not None
    assert manager._menu.objectName() == "TrayMenu"
    assert [action.text() for action in manager._menu.actions() if not action.isSeparator()] == [
        "显示主界面",
        "开始推理",
        "截图",
        "退出",
    ]

    source = (
        PROJECT_ROOT / "yolov8" / "gui" / "utils" / "tray_manager.py"
    ).read_text(encoding="utf-8")
    assert ".setStyleSheet(" not in source
    assert "#080B14" not in source

    for theme_name in ("command_center.qss", "command_center_light.qss"):
        qss = (
            PROJECT_ROOT / "yolov8" / "gui" / "styles" / theme_name
        ).read_text(encoding="utf-8")
        assert "QMenu#TrayMenu" in qss
        assert "QMenu#TrayMenu::item:selected" in qss

    manager.shutdown()
