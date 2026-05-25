import pytest

from yolov8.gui.widgets import multi_cam_page as multi_cam_page_module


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
