import pytest

from yolov8.gui.widgets import multi_cam_page as multi_cam_page_module
from yolov8.gui.widgets import multi_cam_page_helpers
from PySide6.QtGui import QImage, QPixmap


@pytest.fixture
def multi_cam_page(qtbot):
    page = multi_cam_page_module.MultiCamPage()
    qtbot.addWidget(page)
    return page


def test_multi_cam_page_initialization(multi_cam_page):
    assert multi_cam_page._cam_spin.value() == 2
    assert len(multi_cam_page._displays) == 2
    assert multi_cam_page_module._MultiCamThread.__module__.endswith(
        "multi_cam_page_helpers"
    )
    assert multi_cam_page._build_ui.__module__.endswith(
        "multi_cam_page_sections"
    )
    assert multi_cam_page._btn_run.text() == "开始"
    assert multi_cam_page._thread is None


def test_multi_cam_page_spinbox_changes_grid(multi_cam_page, qtbot):
    assert len(multi_cam_page._displays) == 2

    multi_cam_page._cam_spin.setValue(4)
    qtbot.wait(50)

    assert len(multi_cam_page._displays) == 4
    for label in multi_cam_page._displays:
        assert "等待中" in label.text()


def test_cleanup_thread_releases_memory(multi_cam_page):
    class FakeThread:
        pass

    multi_cam_page._thread = FakeThread()
    assert multi_cam_page._thread is not None

    multi_cam_page._cleanup_thread()
    assert multi_cam_page._thread is None


def test_on_frame_accepts_worker_qimage_and_keeps_ui_pixmap(multi_cam_page):
    image = QImage(16, 16, QImage.Format.Format_RGB888)
    image.fill(0)

    multi_cam_page._on_frame(0, image)

    assert isinstance(multi_cam_page._latest_frames[0], QPixmap)
    assert multi_cam_page._displays[0].pixmap() is not None


def test_multicam_thread_releases_captures_after_read_error(monkeypatch):
    released = []

    class FakeCap:
        def isOpened(self):
            return True

        def read(self):
            raise RuntimeError("camera read failed")

        def release(self):
            released.append(True)

    class FakeYOLO:
        def __init__(self, _model_path):
            pass

    class FakeAlertEngine:
        def load_rules(self):
            pass

    monkeypatch.setitem(
        __import__("sys").modules,
        "ultralytics",
        type("FakeUltralytics", (), {"YOLO": FakeYOLO}),
    )
    monkeypatch.setitem(
        __import__("sys").modules,
        "torch",
        type("FakeTorch", (), {"cuda": type("Cuda", (), {"is_available": staticmethod(lambda: False)})}),
    )
    monkeypatch.setitem(
        __import__("sys").modules,
        "yolov8.core.alert_rule_engine",
        type("FakeAlertRuleModule", (), {"AlertRuleEngine": FakeAlertEngine}),
    )
    monkeypatch.setattr(multi_cam_page_helpers.cv2, "VideoCapture", lambda _index: FakeCap())

    thread = multi_cam_page_module._MultiCamThread(
        "dummy.pt",
        1,
        0.25,
        enable_reid=False,
        enable_nvr=False,
    )
    thread.run()

    assert released == [True]
