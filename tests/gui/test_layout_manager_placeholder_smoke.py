from pathlib import Path

from PySide6.QtWidgets import QLabel, QWidget

from yolov8.gui.main_window.layout_manager import LayoutManager


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_home_empty_state_uses_semantic_theme_roles(qtbot):
    host = QWidget()
    qtbot.addWidget(host)
    empty_state = LayoutManager._create_home_empty_state(host)

    assert empty_state.objectName() == "EmptyStatePanel"
    assert empty_state.findChild(QLabel, "EmptyStateBadge") is not None
    title = empty_state.findChild(QLabel, "HomeEmptyStateTitle")
    detail = empty_state.findChild(QLabel, "HomeEmptyStateDetail")
    assert title is not None and title.text()
    assert detail is not None and detail.text()

    source = (
        PROJECT_ROOT / "yolov8" / "gui" / "main_window" / "layout_manager.py"
    ).read_text(encoding="utf-8")
    assert ".setStyleSheet(" not in source

    required_selectors = (
        "QFrame#EmptyStatePanel",
        "QLabel#EmptyStateBadge",
        "QLabel#HomeEmptyStateTitle",
        "QLabel#HomeEmptyStateDetail",
    )
    for theme_name in ("command_center.qss", "command_center_light.qss"):
        qss = (
            PROJECT_ROOT / "yolov8" / "gui" / "styles" / theme_name
        ).read_text(encoding="utf-8")
        for selector in required_selectors:
            assert selector in qss
        assert "DialogPagePlaceholder" not in qss


def test_home_runtime_status_tracks_inference_lifecycle(qtbot):
    host = QWidget()
    qtbot.addWidget(host)
    manager = LayoutManager(host)

    manager.set_inference_mode(True)
    assert manager.home_empty_state.objectName() == "LoadingStatePanel"
    assert manager._home_status_badge.objectName() == "LoadingStateBadge"
    assert manager._home_status_badge.text() == "LIVE"
    assert manager._home_status_title.text() == "推理中 · 实时画面已连接"

    manager.set_home_runtime_status("Reconnecting")
    assert manager._home_status_badge.text() == "RETRY"
    assert "正在重连" in manager._home_status_title.text()

    manager.set_home_runtime_status("Error")
    assert manager.home_empty_state.objectName() == "ErrorStatePanel"
    assert manager._home_status_badge.objectName() == "ErrorStateBadge"
    assert manager._home_status_badge.text() == "ERROR"

    manager.set_inference_mode(False)
    assert manager.home_empty_state.objectName() == "EmptyStatePanel"
    assert manager._home_status_badge.objectName() == "EmptyStateBadge"
    assert manager._home_status_badge.text() == "READY"
    assert manager._home_status_title.text() == "待机 · 当前没有活动推理流"
