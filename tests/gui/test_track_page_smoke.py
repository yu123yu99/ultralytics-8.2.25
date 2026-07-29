from pathlib import Path

from PySide6.QtGui import QColor, QImage, QPalette, QPixmap

from yolov8.gui.widgets import track_page as track_page_module
from yolov8.gui.utils.qss_loader import load_stylesheet


def _dark_pixel_ratio(widget, *, threshold: float = 120.0) -> float:
    image = widget.grab().toImage().convertToFormat(QImage.Format.Format_RGB32)
    dark_pixels = 0
    total_pixels = image.width() * image.height()
    for y in range(image.height()):
        for x in range(image.width()):
            color = QColor(image.pixel(x, y))
            luminance = 0.2126 * color.red() + 0.7152 * color.green() + 0.0722 * color.blue()
            dark_pixels += luminance < threshold
    return dark_pixels / max(total_pixels, 1)


def test_track_page_uses_extracted_helpers_and_sections(qtbot):
    page = track_page_module.TrackPage()
    qtbot.addWidget(page)

    assert page is not None
    assert track_page_module._TrackThread.__module__.endswith("track_page_helpers")
    assert page._build_ui.__module__.endswith("track_page_sections")
    assert page._tracker_combo.count() == 2


def test_track_page_support_matrix_visible(qtbot):
    page = track_page_module.TrackPage()
    qtbot.addWidget(page)

    assert page._support_table.rowCount() > 0
    assert "跟踪链" in page._support_summary_lbl.text()


def test_track_page_light_theme_keeps_video_dark_and_stats_readable(qtbot, qapp):
    previous_stylesheet = qapp.styleSheet()
    qapp.setStyleSheet(load_stylesheet("command_center_light"))
    try:
        page = track_page_module.TrackPage()
        qtbot.addWidget(page)
        page.resize(1000, 760)
        page.show()
        qapp.processEvents()

        stat_color = page._stat_fps.palette().color(QPalette.ColorRole.WindowText)
        assert _dark_pixel_ratio(page._video_lbl) > 0.90
        assert stat_color.value() < 150
    finally:
        qapp.setStyleSheet(previous_stylesheet)


def test_track_page_stats_update_refreshes_labels(qtbot):
    page = track_page_module.TrackPage()
    qtbot.addWidget(page)

    page._on_stats(
        {
            "fps": 28.5,
            "count": 4,
            "track_ids": [1, 2, 3, 4, 5],
            "tracker": "botsort",
        }
    )

    assert page._stat_fps.text() == "FPS: 28.5"
    assert "4" in page._stat_count.text()
    assert "[1, 2, 3, 4, 5]" in page._stat_ids.text()
    assert "botsort" in page._stat_type.text()


def test_track_page_finished_resets_button_and_status(qtbot, monkeypatch):
    notifications = []
    monkeypatch.setattr(
        track_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", **_kwargs: notifications.append((message, level)),
    )

    page = track_page_module.TrackPage()
    qtbot.addWidget(page)
    page._btn_run.setText("停止跟踪")
    page._video_lbl.setPixmap(QPixmap(10, 10))

    page._on_finished()

    assert notifications[-1][1] == "INFO"


def test_track_page_error_feedback_uses_configured_preview_and_toast_duration(qtbot, monkeypatch):
    page = track_page_module.TrackPage()
    qtbot.addWidget(page)

    defaults = {
        "track_page.status_error_preview_max_chars": 6,
        "track_page.toast_error_message_max_chars": 4,
        "track_page.toast_error_duration_ms": 1400,
    }
    monkeypatch.setattr(
        track_page_module,
        "get_gui_int_default",
        lambda key: defaults[key],
        raising=False,
    )
    notifications = []
    monkeypatch.setattr(
        track_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", duration_ms=None, **_kwargs: notifications.append(
            (message, level, duration_ms)
        ),
    )

    page._on_error("abcdefghij")

    assert page._status_lbl.text().endswith("abcdef...")
    assert notifications[-1][0].endswith("abcd...")
    assert notifications[-1][1] == "ERROR"
    assert notifications[-1][2] == 1400


def test_track_page_finished_toast_uses_configured_duration(qtbot, monkeypatch):
    page = track_page_module.TrackPage()
    qtbot.addWidget(page)

    monkeypatch.setattr(
        track_page_module,
        "get_gui_int_default",
        lambda key: {"track_page.toast_info_duration_ms": 1100}[key],
        raising=False,
    )
    notifications = []
    monkeypatch.setattr(
        track_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", duration_ms=None, **_kwargs: notifications.append(
            (message, level, duration_ms)
        ),
    )

    page._on_finished()

    assert notifications[-1][1] == "INFO"
    assert notifications[-1][2] == 1100


def test_track_page_error_toast_is_not_overwritten_by_finished(qtbot, monkeypatch):
    page = track_page_module.TrackPage()
    qtbot.addWidget(page)

    defaults = {
        "track_page.status_error_preview_max_chars": 6,
        "track_page.toast_error_message_max_chars": 4,
        "track_page.toast_error_duration_ms": 1400,
        "track_page.toast_info_duration_ms": 1100,
    }
    monkeypatch.setattr(
        track_page_module,
        "get_gui_int_default",
        lambda key: defaults[key],
        raising=False,
    )
    notifications = []
    monkeypatch.setattr(
        track_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", duration_ms=None, **_kwargs: notifications.append(
            (message, level, duration_ms)
        ),
    )

    page._on_error("abcdefghij")
    error_status = page._status_lbl.text()
    page._on_finished()

    assert page._status_lbl.text() == error_status
    assert notifications[-1][1] == "ERROR"
    assert notifications[-1][2] == 1400


def test_track_page_has_no_inline_error_preview_slices():
    source = Path(track_page_module.__file__).read_text(encoding="utf-8")

    assert "msg[:50]" not in source
    assert "msg[:30]" not in source


def test_track_page_disables_button_for_classification_model(qtbot, monkeypatch):
    class _DummyConfig:
        def get_model_path(self, default="yolov8/weights/yolov8n.pt"):
            return "yolov8/weights/yolov8n-cls.pt"

    monkeypatch.setattr(track_page_module, "GUIConfigManager", lambda: _DummyConfig())

    page = track_page_module.TrackPage()
    qtbot.addWidget(page)

    assert page._btn_run.isEnabled() is False
    assert "图像分类" in page._btn_run.toolTip()


def test_track_page_enables_button_for_external_yolox_runtime(qtbot, monkeypatch, tmp_path):
    runtime_dir = tmp_path / "yolox"
    (runtime_dir / "tools").mkdir(parents=True)
    (runtime_dir / "tools" / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "tools" / "eval.py").write_text("print('eval')\n", encoding="utf-8")
    (runtime_dir / "tools" / "demo.py").write_text("print('predict')\n", encoding="utf-8")
    (runtime_dir / "tools" / "export_onnx.py").write_text("print('export')\n", encoding="utf-8")
    (runtime_dir / "tools" / "export_torchscript.py").write_text("print('export ts')\n", encoding="utf-8")

    class _DummyConfig:
        def get_model_path(self, default="yolov8/weights/yolov8n.pt"):
            return "weights/yolox_s.pth"

        def get(self, key: str, default=None):
            if key == "ecosystem_runtime.yolox.root":
                return str(runtime_dir)
            return default

    monkeypatch.setattr(track_page_module, "GUIConfigManager", lambda: _DummyConfig())

    page = track_page_module.TrackPage()
    qtbot.addWidget(page)

    assert page._btn_run.isEnabled() is True
    assert page._btn_run.toolTip() == ""


def test_track_page_enables_button_for_legacy_segment_runtime(qtbot, monkeypatch, tmp_path):
    runtime_dir = tmp_path / "yolov5"
    (runtime_dir / "segment").mkdir(parents=True)
    (runtime_dir / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "val.py").write_text("print('val')\n", encoding="utf-8")
    (runtime_dir / "export.py").write_text("print('export')\n", encoding="utf-8")
    (runtime_dir / "segment" / "train.py").write_text("print('seg train')\n", encoding="utf-8")
    (runtime_dir / "segment" / "val.py").write_text("print('seg val')\n", encoding="utf-8")
    (runtime_dir / "segment" / "predict.py").write_text("print('seg predict')\n", encoding="utf-8")

    class _DummyConfig:
        def get_model_path(self, default="yolov8/weights/yolov8n.pt"):
            return "weights/yolov5n-seg.pt"

        def get(self, key: str, default=None):
            if key == "legacy_runtime.yolov5.root":
                return str(runtime_dir)
            return default

    monkeypatch.setattr(track_page_module, "GUIConfigManager", lambda: _DummyConfig())

    page = track_page_module.TrackPage()
    qtbot.addWidget(page)

    assert page._btn_run.isEnabled() is True
    assert page._btn_run.toolTip() == ""
