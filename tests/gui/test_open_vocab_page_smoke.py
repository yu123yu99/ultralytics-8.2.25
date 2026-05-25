from PySide6.QtGui import QPixmap

from yolov8.gui.widgets import open_vocab_page as open_vocab_page_module
from yolov8.gui.widgets import open_vocab_page_helpers as open_vocab_helpers_module
from yolov8.gui.widgets.gui_defaults import get_gui_float_default


def test_open_vocab_page_uses_extracted_helpers_and_sections(qtbot, monkeypatch):
    monkeypatch.setattr(
        open_vocab_page_module.QTimer,
        "singleShot",
        lambda *_args, **_kwargs: None,
    )

    page = open_vocab_page_module.OpenVocabPage()
    qtbot.addWidget(page)

    assert page is not None
    assert open_vocab_page_module._DetectWorker.__module__.endswith(
        "open_vocab_page_helpers"
    )
    assert page._build_ui.__module__.endswith("open_vocab_page_sections")
    assert page._make_header.__module__.endswith("open_vocab_page_sections")
    assert page._make_control_panel.__module__.endswith("open_vocab_page_sections")
    assert page._make_canvas_area.__module__.endswith("open_vocab_page_sections")
    assert page._conf_spin.value() == get_gui_float_default("open_vocab.conf")


def test_open_vocab_page_result_ready_updates_summary_and_log(qtbot, monkeypatch):
    monkeypatch.setattr(
        open_vocab_page_module.QTimer,
        "singleShot",
        lambda *_args, **_kwargs: None,
    )

    page = open_vocab_page_module.OpenVocabPage()
    qtbot.addWidget(page)
    page.resize(640, 420)
    page._current_pixmap = QPixmap(320, 200)
    page._current_pixmap.fill()
    page._display_pixmap = page._current_pixmap

    detections = [
        {
            "class_name": "forklift",
            "conf": 0.91,
            "bbox_xyxy": [10, 20, 120, 140],
        },
        {
            "class_name": "helmet",
            "conf": 0.76,
            "bbox_xyxy": [150, 40, 250, 150],
        },
    ]

    page._on_result_ready(detections, "yolo_world")

    assert page._box_count_lbl.text() == "检测结果数: 2"
    assert "forklift" in page._result_log.toPlainText()
    assert "helmet" in page._result_log.toPlainText()
    assert "yolo_world" in page._status.text()
    assert page._display_pixmap is not None


def test_open_vocab_page_detect_error_updates_status(qtbot, monkeypatch):
    monkeypatch.setattr(
        open_vocab_page_module.QTimer,
        "singleShot",
        lambda *_args, **_kwargs: None,
    )

    page = open_vocab_page_module.OpenVocabPage()
    qtbot.addWidget(page)

    page._on_detect_error("boom")

    assert "boom" in page._status.text()
    assert open_vocab_helpers_module._ERROR in page._status.styleSheet()
