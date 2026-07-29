import pytest
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import QFrame, QPushButton, QWidget

from yolov8.gui.utils.qss_loader import load_stylesheet
from yolov8.gui.widgets import open_vocab_page as open_vocab_page_module
from yolov8.gui.widgets.flywheel_page import FlywheelPage
from yolov8.gui.widgets.hard_example_review_page import HardExampleReviewPage
from yolov8.gui.widgets.semantic_search_page import SemanticSearchPage


def _create_page(page_name, monkeypatch):
    if page_name == "semantic_search":
        monkeypatch.setattr(SemanticSearchPage, "_load_engine_async", lambda self: None)
        return SemanticSearchPage()
    if page_name == "open_vocab":
        monkeypatch.setattr(
            open_vocab_page_module.QTimer,
            "singleShot",
            lambda *_args, **_kwargs: None,
        )
        return open_vocab_page_module.OpenVocabPage()
    if page_name == "flywheel":
        monkeypatch.setattr(FlywheelPage, "_load_history", lambda self: None)
        return FlywheelPage()
    return HardExampleReviewPage()


@pytest.mark.parametrize(
    ("theme_name", "expected_panel"),
    [
        ("command_center", "#111827"),
        ("command_center_light", "#ffffff"),
    ],
)
@pytest.mark.parametrize(
    "page_name",
    ["semantic_search", "open_vocab", "flywheel", "hard_review"],
)
def test_ai_workspace_pages_follow_theme_without_local_styles(
    qtbot,
    qapp,
    monkeypatch,
    theme_name,
    expected_panel,
    page_name,
):
    previous_stylesheet = qapp.styleSheet()
    page = None
    try:
        qapp.setStyleSheet(load_stylesheet(theme_name))
        page = _create_page(page_name, monkeypatch)
        qtbot.addWidget(page)
        page.resize(743, 528)
        page.show()
        qtbot.wait(50)
        qapp.processEvents()

        panel = page.findChild(QFrame, "AIControlPanel")
        assert panel is not None
        assert panel.palette().color(QPalette.ColorRole.Window).name() == expected_panel
        assert page.objectName() == "AIWorkspacePage"
        assert page.minimumSizeHint().width() <= 743
        assert page.styleSheet() == ""
        assert all(widget.styleSheet() == "" for widget in page.findChildren(QWidget))
        assert all(
            button.height() >= 32
            for button in page.findChildren(QPushButton)
            if button.isVisible() and button.text().strip()
        )
    finally:
        if page is not None:
            page.close()
        qapp.setStyleSheet(previous_stylesheet)


def test_open_vocab_preview_canvas_stays_dark_in_light_theme(
    qtbot,
    qapp,
    monkeypatch,
):
    previous_stylesheet = qapp.styleSheet()
    page = None
    try:
        qapp.setStyleSheet(load_stylesheet("command_center_light"))
        monkeypatch.setattr(
            open_vocab_page_module.QTimer,
            "singleShot",
            lambda *_args, **_kwargs: None,
        )
        page = open_vocab_page_module.OpenVocabPage()
        qtbot.addWidget(page)
        page.resize(743, 528)
        page.show()
        qtbot.wait(50)
        qapp.processEvents()

        assert (
            page._canvas.palette().color(QPalette.ColorRole.Window).name()
            == "#0a0e1a"
        )
        assert (
            page._vocab_edit.palette().color(QPalette.ColorRole.Base).name()
            == "#f8fafc"
        )
    finally:
        if page is not None:
            page.close()
        qapp.setStyleSheet(previous_stylesheet)
