from pathlib import Path

from PySide6.QtGui import QPixmap

from yolov8.gui.widgets import vlm_page as vlm_page_module
from yolov8.gui.widgets import vlm_page_helpers as vlm_helpers_module


def test_vlm_page_uses_extracted_helpers_and_sections(qtbot):
    page = vlm_page_module.VLMPage()
    qtbot.addWidget(page)

    assert page is not None
    assert vlm_page_module._VLMThread.__module__.endswith("vlm_page_helpers")
    assert page._build_ui.__module__.endswith("vlm_page_sections")
    assert page._backend_combo.count() == len(vlm_helpers_module._BACKENDS)


def test_vlm_page_feed_pixmap_updates_live_image_and_context(qtbot, monkeypatch, tmp_path):
    page = vlm_page_module.VLMPage()
    qtbot.addWidget(page)

    class _FakeTemporalContext:
        def __init__(self):
            self.frame_count = 0

        def push(self, snapshot):
            self.frame_count += 1

    fake_ctx = _FakeTemporalContext()
    monkeypatch.setattr(page, "_get_temporal_ctx", lambda: fake_ctx)
    monkeypatch.setattr(vlm_page_module.tempfile, "mktemp", lambda suffix=".png": str(tmp_path / f"frame{suffix}"))

    pixmap = QPixmap(64, 64)
    pixmap.fill()

    page.feed_pixmap(pixmap, detections=[{"class_name": "person", "conf": 0.8}])

    assert page._image_path.endswith(".png")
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
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page._image_path = str(Path("D:/does/not/exist.png"))
    page._on_send()

    assert notifications[-1] == ("请先选择有效图片", "WARN")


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
