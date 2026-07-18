from pathlib import Path

from PySide6.QtWidgets import QLabel

from yolov8.gui.main_window.layout_manager import LayoutManager


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_dialog_page_placeholder_uses_semantic_theme_roles(qtbot):
    placeholder = LayoutManager._make_placeholder("market")
    qtbot.addWidget(placeholder)

    assert placeholder.objectName() == "DialogPagePlaceholder"
    assert placeholder.findChild(QLabel, "DialogPagePlaceholderIcon") is not None
    title = placeholder.findChild(QLabel, "DialogPagePlaceholderTitle")
    detail = placeholder.findChild(QLabel, "DialogPagePlaceholderDetail")
    assert title is not None and title.text() == "模型市场"
    assert detail is not None and detail.text()

    source = (
        PROJECT_ROOT / "yolov8" / "gui" / "main_window" / "layout_manager.py"
    ).read_text(encoding="utf-8")
    assert ".setStyleSheet(" not in source

    required_selectors = (
        "QWidget#DialogPagePlaceholder",
        "QLabel#DialogPagePlaceholderIcon",
        "QLabel#DialogPagePlaceholderTitle",
        "QLabel#DialogPagePlaceholderDetail",
    )
    for theme_name in ("command_center.qss", "command_center_light.qss"):
        qss = (
            PROJECT_ROOT / "yolov8" / "gui" / "styles" / theme_name
        ).read_text(encoding="utf-8")
        for selector in required_selectors:
            assert selector in qss
