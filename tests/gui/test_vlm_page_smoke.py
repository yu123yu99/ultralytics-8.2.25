from pathlib import Path

import numpy as np
from PySide6.QtGui import QPalette, QPixmap
from PySide6.QtWidgets import QWidget

from yolov8.gui.utils.qss_loader import load_stylesheet
from yolov8.gui.widgets import vlm_page as vlm_page_module
from yolov8.gui.widgets import vlm_page_helpers as vlm_helpers_module


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class _PathHelper:
    def __init__(self, temp_dir: Path) -> None:
        self.temp_dir = temp_dir

    def get_temp_cache_dir(self, create=False):
        if create:
            self.temp_dir.mkdir(parents=True, exist_ok=True)
        return self.temp_dir


def _patch_vlm_page_defaults(monkeypatch, tmp_path):
    values = {
        "vlm_page.live_frame_prefix": "live_",
        "vlm_page.live_frame_extension": ".bmp",
        "vlm_page.mosaic_prefix": "mosaic_",
        "vlm_page.mosaic_extension": ".png",
    }
    monkeypatch.setattr(
        vlm_page_module,
        "get_gui_default",
        lambda key: values[key],
        raising=False,
    )
    monkeypatch.setattr(
        vlm_page_module,
        "get_path_helper",
        lambda: _PathHelper(tmp_path / "vlm-temp"),
        raising=False,
    )


def _patch_vlm_feedback_defaults(monkeypatch):
    values = {
        "vlm_page.prompt_preview_max_chars": 8,
        "vlm_page.error_message_max_chars": 5,
        "vlm_page.toast_start_duration_ms": 1100,
        "vlm_page.toast_success_duration_ms": 1200,
        "vlm_page.toast_warning_duration_ms": 1300,
        "vlm_page.toast_error_duration_ms": 1400,
        "vlm_page.toast_info_duration_ms": 1500,
    }
    monkeypatch.setattr(
        vlm_page_module,
        "get_gui_int_default",
        lambda key: values[key],
        raising=False,
    )


def test_vlm_page_uses_extracted_helpers_and_sections(qtbot):
    page = vlm_page_module.VLMPage()
    qtbot.addWidget(page)

    assert page is not None
    assert vlm_page_module._VLMThread.__module__.endswith("vlm_page_helpers")
    assert page._build_ui.__module__.endswith("vlm_page_sections")
    assert page._backend_combo.count() == len(vlm_helpers_module._BACKENDS)


def test_vlm_page_surfaces_follow_application_theme(qtbot, qapp):
    previous_stylesheet = qapp.styleSheet()
    page = None
    try:
        for theme_name, expected_text, expected_base in (
            ("command_center", "#d1d5db", "#0a0e1a"),
            ("command_center_light", "#1f2937", "#f8fafc"),
        ):
            qapp.setStyleSheet(load_stylesheet(theme_name))
            page = vlm_page_module.VLMPage()
            qtbot.addWidget(page)
            page.resize(1024, 720)
            page.show()
            qtbot.wait(50)
            qapp.processEvents()

            for text_edit in (page._prompt_edit, page._result_edit):
                palette = text_edit.palette()
                assert palette.color(QPalette.ColorRole.Text).name() == expected_text
                assert palette.color(QPalette.ColorRole.Base).name() == expected_base
            assert page.styleSheet() == ""
            assert all(widget.styleSheet() == "" for widget in page.findChildren(QWidget))

            page.close()
            page = None
            qapp.processEvents()
    finally:
        if page is not None:
            page.close()
        qapp.setStyleSheet(previous_stylesheet)


def test_vlm_page_choose_image_uses_configured_dialog_defaults(qtbot, monkeypatch, tmp_path):
    selected = tmp_path / "picked.bmp"
    values = {
        "vlm_page.image_dialog_title": "Pick VLM image",
        "vlm_page.image_dialog_default_dir": str(tmp_path / "images"),
        "vlm_page.image_dialog_filters": "Bitmap (*.bmp)",
    }
    calls = []
    monkeypatch.setattr(
        vlm_page_module,
        "get_gui_default",
        lambda key: values[key],
        raising=False,
    )
    monkeypatch.setattr(
        vlm_page_module.QFileDialog,
        "getOpenFileName",
        lambda parent, title, directory, filters: calls.append(
            (parent, title, directory, filters)
        )
        or (str(selected), "Bitmap (*.bmp)"),
    )
    page = vlm_page_module.VLMPage()
    qtbot.addWidget(page)

    page._on_choose_image()

    assert calls == [(page, "Pick VLM image", str(tmp_path / "images"), "Bitmap (*.bmp)")]
    assert page._image_path == str(selected)
    assert page._img_lbl.text() == selected.name


def test_vlm_page_feed_pixmap_updates_live_image_and_context(qtbot, monkeypatch, tmp_path):
    _patch_vlm_page_defaults(monkeypatch, tmp_path)
    page = vlm_page_module.VLMPage()
    qtbot.addWidget(page)

    class _FakeTemporalContext:
        def __init__(self):
            self.frame_count = 0

        def push(self, snapshot):
            self.frame_count += 1

    fake_ctx = _FakeTemporalContext()
    monkeypatch.setattr(page, "_get_temporal_ctx", lambda: fake_ctx)

    pixmap = QPixmap(64, 64)
    pixmap.fill()

    page.feed_pixmap(pixmap, detections=[{"class_name": "person", "conf": 0.8}])

    image_path = Path(page._image_path)
    assert image_path.parent == tmp_path / "vlm-temp"
    assert image_path.name.startswith("live_")
    assert image_path.suffix == ".bmp"
    assert "[实时帧]" in page._img_lbl.text()
    assert fake_ctx.frame_count == 1
    assert page._frame_count_lbl.text() == "已缓存: 1 帧"


def test_vlm_page_send_warns_without_valid_image(qtbot, monkeypatch):
    page = vlm_page_module.VLMPage()
    qtbot.addWidget(page)

    notifications = []
    monkeypatch.setattr(
        vlm_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", duration_ms=None, **kwargs: notifications.append(
            (message, level, duration_ms)
        ),
    )

    page._image_path = str(Path("D:/does/not/exist.png"))
    page._on_send()

    assert notifications[-1][:2] == ("请先选择有效图片", "WARN")


def test_vlm_page_result_output_escapes_dynamic_content_and_inherits_theme(
    qtbot, monkeypatch, tmp_path
):
    class _Signal:
        def connect(self, callback):
            self.callback = callback

    class _DummyThread:
        def __init__(self, **kwargs):
            self.result_ready = _Signal()
            self.error_occurred = _Signal()
            self.finished = _Signal()

        def start(self):
            return None

    monkeypatch.setattr(vlm_page_module, "_VLMThread", _DummyThread)
    monkeypatch.setattr(
        vlm_page_module.ToastNotification,
        "show_message",
        lambda *args, **kwargs: None,
    )

    page = vlm_page_module.VLMPage()
    qtbot.addWidget(page)
    image_path = tmp_path / "input.png"
    image_path.touch()

    page._launch_vlm(str(image_path), "inspect <b>prompt</b>")
    page._on_result("<i>answer</i> visible")
    page._on_error("<failure> reason")

    plain_text = page._result_edit.toPlainText()
    rich_text = page._result_edit.toHtml().lower()
    assert "提示词: inspect <b>prompt</b>" in plain_text
    assert "<i>answer</i> visible" in plain_text
    assert "[错误] <failure> reason" in plain_text
    assert "#ef4444" not in rich_text


def test_vlm_page_feedback_uses_configured_preview_and_toast_durations(
    qtbot, monkeypatch, tmp_path
):
    _patch_vlm_feedback_defaults(monkeypatch)

    class _Signal:
        def connect(self, callback):
            self.callback = callback

    class _DummyThread:
        def __init__(self, **kwargs):
            self.result_ready = _Signal()
            self.error_occurred = _Signal()
            self.finished = _Signal()

        def start(self):
            return None

    notifications = []
    monkeypatch.setattr(vlm_page_module, "_VLMThread", _DummyThread)
    monkeypatch.setattr(
        vlm_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", duration_ms=None, **kwargs: notifications.append(
            (message, level, duration_ms)
        ),
    )

    page = vlm_page_module.VLMPage()
    qtbot.addWidget(page)
    image_path = tmp_path / "input.png"
    image_path.touch()

    page._launch_vlm(str(image_path), "abcdefghijklmnop")
    page._on_result("done")
    page._on_error("0123456789")
    page._on_clear_context()

    plain_text = page._result_edit.toPlainText()
    assert "提示词: abcdefgh..." in plain_text
    assert "提示词: abcdefghi" not in plain_text
    assert notifications[-4][1:] == ("INFO", 1100)
    assert notifications[-3] == ("VLM 分析完成", "OK", 1200)
    assert notifications[-2] == ("VLM 错误: 01234...", "ERROR", 1400)
    assert notifications[-1] == ("时序上下文已清空", "INFO", 1500)


def test_vlm_page_temporal_mosaic_uses_configured_temp_path(qtbot, monkeypatch, tmp_path):
    _patch_vlm_page_defaults(monkeypatch, tmp_path)

    class _FakeTemporalContext:
        frame_count = 1

        def build_temporal_prompt(self, question):
            return f"context: {question}"

        def build_keyframe_mosaic(self):
            return np.zeros((8, 8, 3), dtype=np.uint8)

    writes = []
    launched = []
    import cv2

    monkeypatch.setattr(
        cv2,
        "imwrite",
        lambda path, mosaic: writes.append((Path(path), mosaic)) or True,
    )

    page = vlm_page_module.VLMPage()
    qtbot.addWidget(page)
    monkeypatch.setattr(page, "_get_temporal_ctx", lambda: _FakeTemporalContext())
    monkeypatch.setattr(
        page,
        "_launch_vlm",
        lambda image_path, prompt, mosaic_path=None: launched.append(
            (Path(image_path), prompt, Path(mosaic_path) if mosaic_path else None)
        ),
    )
    page._prompt_edit.setPlainText("check scene")

    page._on_temporal_analyze()

    assert len(writes) == 1
    mosaic_path = writes[0][0]
    assert mosaic_path.parent == tmp_path / "vlm-temp"
    assert mosaic_path.name.startswith("mosaic_")
    assert mosaic_path.suffix == ".png"
    assert launched == [(mosaic_path, "context: check scene", mosaic_path)]


def test_vlm_page_source_avoids_unsafe_tempfile_defaults():
    source = (PROJECT_ROOT / "yolov8" / "gui" / "widgets" / "vlm_page.py").read_text(
        encoding="utf-8"
    )
    assert "tempfile.mktemp" not in source
    assert 'suffix=".png"' not in source
    assert 'suffix="_mosaic.jpg"' not in source
    assert "prompt[:80]" not in source
    assert "msg[:40]" not in source
    assert '"选择图片"' not in source
    assert '"图片文件 (*.png *.jpg *.jpeg *.bmp *.webp)"' not in source


def test_vlm_thread_mock_backend_runs_to_result(qtbot, tmp_path):
    image_path = tmp_path / "vlm_input.png"
    pixmap = QPixmap(32, 32)
    pixmap.fill()
    assert pixmap.save(str(image_path))

    thread = vlm_helpers_module._VLMThread(
        image_path=str(image_path),
        prompt="count visible objects",
        backend="mock",
        api_key="",
    )
    results = []
    errors = []
    thread.result_ready.connect(results.append)
    thread.error_occurred.connect(errors.append)

    thread.start()
    with qtbot.waitSignal(thread.finished, timeout=10000):
        pass

    assert not errors
    assert results and "[Mock]" in results[-1]
