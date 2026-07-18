from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QFrame, QLabel, QPushButton, QWidget

from yolov8.gui.utils.qss_loader import load_stylesheet
from yolov8.gui.widgets.shortcut_panel import ShortcutPanel


def _contrast_ratio(foreground: QColor, background: QColor) -> float:
    def _luminance(color: QColor) -> float:
        channels = []
        for value in (color.redF(), color.greenF(), color.blueF()):
            channels.append(
                value / 12.92
                if value <= 0.04045
                else ((value + 0.055) / 1.055) ** 2.4
            )
        return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]

    lighter = max(_luminance(foreground), _luminance(background))
    darker = min(_luminance(foreground), _luminance(background))
    return (lighter + 0.05) / (darker + 0.05)


def test_shortcut_panel_uses_global_theme_roles_and_closes(qtbot, qapp):
    for theme in ("command_center", "command_center_light"):
        stylesheet = load_stylesheet(theme)
        assert "QFrame#ShortcutPanel" in stylesheet
        assert "QLabel#ShortcutPanelTitle" in stylesheet
        assert "QPushButton#ShortcutPanelCloseBtn" in stylesheet

    previous_stylesheet = qapp.styleSheet()
    qapp.setStyleSheet(load_stylesheet("command_center_light"))
    host = QWidget()
    panel = None
    try:
        host.resize(1100, 760)
        host.show()
        panel = ShortcutPanel(host)
        panel.show_panel()
        qtbot.wait(180)

        key_labels = panel.findChildren(QLabel, "KeyboardHintKey")
        descriptions = panel.findChildren(QLabel, "KeyboardHintLabel")
        close_button = panel.findChild(QPushButton, "ShortcutPanelCloseBtn")
        assert panel.findChild(QLabel, "ShortcutPanelTitle") is not None
        assert panel.findChild(QFrame, "SeparatorLine") is not None
        assert len(key_labels) == len(ShortcutPanel._SHORTCUTS)
        assert len(descriptions) == len(ShortcutPanel._SHORTCUTS)
        assert panel.findChild(QLabel, "SecondaryText") is not None
        assert close_button is not None
        description_color = descriptions[0].palette().color(
            QPalette.ColorRole.WindowText
        )
        assert _contrast_ratio(description_color, QColor("#FFFFFF")) >= 4.5

        for widget in [
            panel,
            *panel.findChildren(QLabel),
            *panel.findChildren(QPushButton),
            *panel.findChildren(QFrame),
        ]:
            assert widget.styleSheet() == ""

        qtbot.mouseClick(close_button, Qt.MouseButton.LeftButton)
        assert panel.isVisible() is False
    finally:
        if panel is not None:
            panel.close()
        host.close()
        qapp.processEvents()
        qapp.setStyleSheet(previous_stylesheet)
