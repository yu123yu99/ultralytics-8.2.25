from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut

from yolov8.gui.main_window import window as main_window_module
from yolov8.gui.main_window.quick_actions import QUICK_ACTIONS
from yolov8.gui.utils.dialog_factory import DialogFactory
from yolov8.gui.widgets.command_palette_dialog import CommandPaletteDialog
from yolov8.gui.widgets.model_evaluation_center_page import ModelEvaluationCenterPage
from yolov8.gui.widgets.industrial_access_center_page import IndustrialAccessCenterPage
from yolov8.gui.widgets.quick_action_panel import QuickActionPanel
from yolov8.gui.widgets.track_page import TrackPage
from yolov8.gui.widgets.train_page import TrainPage


def _disable_background_startup(monkeypatch) -> None:
    monkeypatch.setattr(
        main_window_module.MainWindow,
        "_setup_startup_health_check",
        lambda self: None,
    )
    monkeypatch.setattr(
        main_window_module.MainWindow,
        "_setup_ops_policy_schedule_runner",
        lambda self: None,
    )


def _current_center_tab_id(page) -> str:
    if hasattr(page, "_tab_id_for_index"):
        return page._tab_id_for_index(page._tabs.currentIndex())
    return page.TAB_DEFS[page._tabs.currentIndex()][0]


def test_quick_action_registry_matches_first_screen_cards() -> None:
    assert [action.action_id for action in QUICK_ACTIONS] == [
        "image_detection",
        "video_analysis",
        "realtime_stream",
        "batch_inference",
        "model_training",
        "performance_evaluation",
    ]
    assert [action.label for action in QUICK_ACTIONS] == [
        "图像检测",
        "视频分析",
        "实时推流",
        "批量推理",
        "模型训练",
        "效能评估",
    ]


def test_command_palette_exposes_quick_actions(qtbot) -> None:
    CommandPaletteDialog._reset_state_for_tests()
    entries = main_window_module.MainWindow._build_command_palette_entries()
    entry_by_id = {entry["page_id"]: entry for entry in entries}

    for action in QUICK_ACTIONS:
        assert action.action_id in entry_by_id
        assert entry_by_id[action.action_id]["label"] == action.label
        assert entry_by_id[action.action_id]["group"] == "快速入口"

    dialog = CommandPaletteDialog(entries)
    qtbot.addWidget(dialog)
    dialog._search_edit.setText("批量推理")

    assert dialog._result_list.count() >= 1
    assert dialog._result_list.item(0).data(Qt.ItemDataRole.UserRole) == "batch_inference"


def test_quick_action_panel_lists_all_primary_workflows(qtbot) -> None:
    panel = QuickActionPanel()
    qtbot.addWidget(panel)
    emitted = []
    panel.action_requested.connect(emitted.append)

    assert panel.accessibleName() == "主流程快速入口"
    assert set(panel._buttons) == {action.action_id for action in QUICK_ACTIONS}
    assert panel._buttons["image_detection"].toolTip() == QUICK_ACTIONS[0].description

    qtbot.mouseClick(panel._buttons["batch_inference"], Qt.MouseButton.LeftButton)

    assert emitted == ["batch_inference"]


def test_dialog_factory_registers_batch_process_dialog(qtbot) -> None:
    dialog = DialogFactory.create_dialog("batch_process")

    assert dialog is not None
    qtbot.addWidget(dialog)
    assert dialog.__class__.__name__ == "BatchProcessDialog"


def test_legacy_yoloshow_entrypoint_uses_primary_main_window(qtbot, monkeypatch) -> None:
    _disable_background_startup(monkeypatch)
    from yolov8.gui import main as gui_main
    from yolov8.gui.yoloshow import yoloshow_main

    assert yoloshow_main.main is gui_main.main

    window = yoloshow_main.create_window()
    qtbot.addWidget(window)

    assert isinstance(window, main_window_module.MainWindow)
    window.close()


def test_quick_start_preview_is_marked_as_non_primary(qtbot) -> None:
    from yolov8.tests.test_gui_cards import QuickStartPreview

    preview = QuickStartPreview()
    qtbot.addWidget(preview)

    assert "非正式主界面" in preview.windowTitle()
    assert "视觉预览" in preview.windowTitle()


def test_main_window_quick_actions_reach_real_targets(qtbot, monkeypatch) -> None:
    _disable_background_startup(monkeypatch)
    window = main_window_module.MainWindow()
    qtbot.addWidget(window)

    opened_media = []
    opened_dialogs = []
    monkeypatch.setattr(window.control_bar, "open_media_file", lambda: opened_media.append(True))
    monkeypatch.setattr(window, "open_dialog_by_name", lambda name: opened_dialogs.append(name))

    assert window.open_quick_action("image_detection") is True
    assert opened_media == [True]
    assert window._layout_manager._stacked.currentWidget() is window._layout_manager._dashboard_page
    assert set(window._layout_manager.quick_action_panel._buttons) == {
        action.action_id for action in QUICK_ACTIONS
    }

    assert window.open_quick_action("video_analysis") is True
    assert isinstance(window._layout_manager._pages.get("track"), TrackPage)
    assert window.nav_bar._buttons["track"].isChecked()

    assert window.open_quick_action("realtime_stream") is True
    rtsp_page = window._layout_manager.get_loaded_center_tab("industrial_access_center", "rtsp_manager")
    assert isinstance(window._layout_manager._pages.get("industrial_access_center"), IndustrialAccessCenterPage)
    assert rtsp_page is not None

    assert window.open_quick_action("batch_inference") is True
    assert opened_dialogs == ["batch_process"]

    assert window.open_quick_action("model_training") is True
    assert isinstance(window._layout_manager._pages.get("train"), TrainPage)
    assert window.nav_bar._buttons["train"].isChecked()

    assert window.open_quick_action("performance_evaluation") is True
    validate_page = window._layout_manager.get_loaded_center_tab("model_evaluation_center", "validate")
    assert isinstance(window._layout_manager._pages.get("model_evaluation_center"), ModelEvaluationCenterPage)
    assert validate_page is not None
    assert _current_center_tab_id(window._layout_manager._pages["model_evaluation_center"]) == "validate"

    assert window.open_quick_action("not-a-real-action") is False
    window.close()


def test_main_window_registers_quick_action_shortcuts(qtbot, monkeypatch) -> None:
    _disable_background_startup(monkeypatch)
    window = main_window_module.MainWindow()
    qtbot.addWidget(window)

    assert set(window._quick_action_shortcuts) == {
        action.action_id for action in QUICK_ACTIONS
    }
    for action in QUICK_ACTIONS:
        shortcut = window._quick_action_shortcuts[action.action_id]
        assert shortcut.objectName() == f"QuickActionShortcut_{action.action_id}"
        assert shortcut.context() == Qt.ShortcutContext.WindowShortcut
        assert shortcut.key().toString(QKeySequence.SequenceFormat.PortableText) == action.shortcut

    export_shortcuts = [
        shortcut
        for shortcut in window.findChildren(QShortcut)
        if shortcut.key().toString(QKeySequence.SequenceFormat.PortableText) == "Ctrl+Shift+E"
    ]
    assert export_shortcuts

    opened_dialogs = []
    monkeypatch.setattr(window, "open_dialog_by_name", lambda name: opened_dialogs.append(name))

    window._quick_action_shortcuts["batch_inference"].activated.emit()

    assert opened_dialogs == ["batch_process"]
    window.close()
