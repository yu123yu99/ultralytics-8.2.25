import logging
from types import SimpleNamespace

from PySide6.QtCore import QPoint, QRect
from PySide6.QtWidgets import QLabel

from yolov8.gui.main_window import window as main_window_module
from yolov8.gui.main_window import window_inference_runtime as runtime_module
from yolov8.gui.widgets import project_health_page as health_page_module
from yolov8.gui.widgets.project_health_page_checks import (
    HealthCheckResult,
    STATUS_FAIL,
    STATUS_OK,
    STATUS_WARN,
)


def _stub_health_page(monkeypatch):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: [
            HealthCheckResult("启动自检", STATUS_OK, "测试健康页可打开"),
        ],
    )
    monkeypatch.setattr(
        health_page_module,
        "find_missing_config_paths",
        lambda project_root=None: [],
    )


def test_open_command_target_logs_readable_chinese_when_nav_sync_fails(caplog):
    class _FailingNavBar:
        def blockSignals(self, blocked):
            return False

        def set_page(self, page_id):
            raise RuntimeError("nav boom")

    class _LayoutManager:
        def __init__(self):
            self.switched = []

        def _resolve_page_alias(self, page_id):
            return page_id, {}

        def switch_page_with_context(self, page_id, context):
            self.switched.append((page_id, context))

    class _Window:
        def __init__(self):
            self.nav_bar = _FailingNavBar()
            self._layout_manager = _LayoutManager()

        def open_quick_action(self, page_id):
            return False

    window = _Window()

    with caplog.at_level(logging.WARNING, logger=main_window_module.__name__):
        main_window_module.MainWindow._open_command_target(window, "train")

    assert caplog.messages == ["全局搜索选中导航失败: nav boom"]
    assert window._layout_manager.switched == [("train", {})]


def test_main_window_cancels_close_when_plugin_market_shutdown_is_incomplete(
    monkeypatch,
):
    notifications = []
    monkeypatch.setattr(
        main_window_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    class _MarketPage:
        @staticmethod
        def shutdown():
            return False

    class _LayoutManager:
        _pages = {}

        @staticmethod
        def get_loaded_center_tab(center_page_id, tab_id):
            if (center_page_id, tab_id) == ("plugin_ecosystem_center", "market"):
                return _MarketPage()
            return None

    class _Window:
        _layout_manager = _LayoutManager()

    class _CloseEvent:
        ignored = False

        def ignore(self):
            self.ignored = True

    event = _CloseEvent()

    main_window_module.MainWindow.closeEvent(_Window(), event)

    assert event.ignored is True
    assert notifications == [("插件设备仍在停止，请稍后再次关闭", "WARN")]


def test_main_window_cancels_close_while_test_notification_is_running(monkeypatch):
    notifications = []
    monkeypatch.setattr(
        main_window_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    class _NotificationPage:
        @staticmethod
        def shutdown_background_tasks():
            return False

    class _LayoutManager:
        _pages = {}

        @staticmethod
        def get_loaded_center_tab(center_page_id, tab_id):
            if (center_page_id, tab_id) == (
                "safety_audit_center",
                "notification_hub",
            ):
                return _NotificationPage()
            return None

    class _Window:
        _layout_manager = _LayoutManager()

    class _CloseEvent:
        ignored = False

        def ignore(self):
            self.ignored = True

    event = _CloseEvent()

    main_window_module.MainWindow.closeEvent(_Window(), event)

    assert event.ignored is True
    assert notifications == [("测试通知仍在发送，请稍后再次关闭", "WARN")]


def test_main_window_cancels_close_when_validation_shutdown_is_incomplete(monkeypatch):
    notifications = []
    monkeypatch.setattr(
        main_window_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    class _ValidatePage:
        @staticmethod
        def shutdown_background_tasks():
            return False

    class _LayoutManager:
        _pages = {}

        @staticmethod
        def get_loaded_center_tab(center_page_id, tab_id):
            if (center_page_id, tab_id) == ("model_evaluation_center", "validate"):
                return _ValidatePage()
            return None

    class _Window:
        _layout_manager = _LayoutManager()

    class _CloseEvent:
        ignored = False

        def ignore(self):
            self.ignored = True

    event = _CloseEvent()

    main_window_module.MainWindow.closeEvent(_Window(), event)

    assert event.ignored is True
    assert notifications == [("模型验证或难例导出仍在停止，请稍后再次关闭", "WARN")]


def test_main_window_cancels_close_when_model_export_shutdown_is_incomplete(monkeypatch):
    notifications = []
    monkeypatch.setattr(
        main_window_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    class _ExportPage:
        @staticmethod
        def shutdown_background_tasks():
            return False

    class _LayoutManager:
        _pages = {}

        @staticmethod
        def get_loaded_center_tab(center_page_id, tab_id):
            if (center_page_id, tab_id) == ("model_delivery_center", "export"):
                return _ExportPage()
            return None

    class _Window:
        _layout_manager = _LayoutManager()

    class _CloseEvent:
        ignored = False

        def ignore(self):
            self.ignored = True

    event = _CloseEvent()

    main_window_module.MainWindow.closeEvent(_Window(), event)

    assert event.ignored is True
    assert notifications == [("模型导出仍在停止，请稍后再次关闭", "WARN")]


def test_main_window_cancels_close_when_model_comparison_shutdown_is_incomplete(
    monkeypatch,
):
    notifications = []
    monkeypatch.setattr(
        main_window_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    class _ComparePage:
        @staticmethod
        def shutdown_background_tasks():
            return False

    class _LayoutManager:
        _pages = {}

        @staticmethod
        def get_loaded_center_tab(center_page_id, tab_id):
            if (center_page_id, tab_id) == ("model_evaluation_center", "compare"):
                return _ComparePage()
            return None

    class _Window:
        _layout_manager = _LayoutManager()

    class _CloseEvent:
        ignored = False

        def ignore(self):
            self.ignored = True

    event = _CloseEvent()

    main_window_module.MainWindow.closeEvent(_Window(), event)

    assert event.ignored is True
    assert notifications == [("模型对比仍在停止，请稍后再次关闭", "WARN")]


def test_main_window_cancels_close_when_profiler_shutdown_is_incomplete(monkeypatch):
    notifications = []
    monkeypatch.setattr(
        main_window_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    class _ProfilerPage:
        @staticmethod
        def shutdown_background_tasks():
            return False

    class _LayoutManager:
        _pages = {}

        @staticmethod
        def get_loaded_center_tab(center_page_id, tab_id):
            if (center_page_id, tab_id) == ("model_evaluation_center", "profiler"):
                return _ProfilerPage()
            return None

    class _Window:
        _layout_manager = _LayoutManager()

    class _CloseEvent:
        ignored = False

        def ignore(self):
            self.ignored = True

    event = _CloseEvent()

    main_window_module.MainWindow.closeEvent(_Window(), event)

    assert event.ignored is True
    assert notifications == [("性能分析仍在停止，请稍后再次关闭", "WARN")]


def test_main_window_close_releases_tray_manager(qtbot, monkeypatch):
    _stub_health_page(monkeypatch)

    window = main_window_module.MainWindow()
    qtbot.addWidget(window)

    class _FakeTray:
        def __init__(self):
            self.shutdown_called = False

        def shutdown(self):
            self.shutdown_called = True

    original_tray = window._tray
    if original_tray is not None:
        original_tray.shutdown()

    fake_tray = _FakeTray()
    window._tray = fake_tray

    window.close()

    assert fake_tray.shutdown_called is True
    assert window._tray is None
    assert window._ops_policy_schedule_timer is None
    assert window._startup_health_timer is None
    assert not window.status_bar._clock_timer.isActive()


def test_main_window_close_waits_for_project_health_background_tasks(
    qtbot, monkeypatch
):
    _stub_health_page(monkeypatch)
    notifications = []
    monkeypatch.setattr(
        main_window_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )
    window = main_window_module.MainWindow()
    qtbot.addWidget(window)
    page = window._layout_manager.project_health_page
    shutdown_calls = []
    page.shutdown_background_tasks = lambda: shutdown_calls.append(True) or False

    class _CloseEvent:
        def __init__(self):
            self.accepted = False
            self.ignored = False

        def accept(self):
            self.accepted = True

        def ignore(self):
            self.ignored = True

    event = _CloseEvent()
    window.closeEvent(event)

    assert shutdown_calls == [True]
    assert event.ignored is True
    assert event.accepted is False
    assert notifications[-1] == ("项目健康后台任务仍在结束，请稍后再次关闭", "WARN")

    page.shutdown_background_tasks = lambda: True
    window.close()


def test_main_window_close_waits_for_flywheel_background_tasks(
    qtbot,
    monkeypatch,
):
    _stub_health_page(monkeypatch)
    notifications = []
    monkeypatch.setattr(
        main_window_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )
    window = main_window_module.MainWindow()
    qtbot.addWidget(window)
    shutdown_calls = []
    flywheel_page = SimpleNamespace(
        shutdown_background_tasks=(
            lambda: shutdown_calls.append(True) or False
        )
    )
    window._layout_manager._pages["flywheel"] = flywheel_page

    class _CloseEvent:
        accepted = False
        ignored = False

        def accept(self):
            self.accepted = True

        def ignore(self):
            self.ignored = True

    event = _CloseEvent()
    window.closeEvent(event)

    assert shutdown_calls == [True]
    assert event.ignored is True
    assert event.accepted is False
    assert notifications[-1] == (
        "数据飞轮仍在停止，请稍后再次关闭",
        "WARN",
    )

    flywheel_page.shutdown_background_tasks = lambda: True
    window.close()


def test_main_window_runs_due_ops_policy_schedules_in_background(qtbot, monkeypatch):
    _stub_health_page(monkeypatch)
    notifications = []
    logs = []
    monkeypatch.setattr(
        main_window_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )
    monkeypatch.setattr(
        main_window_module,
        "run_due_ops_policy_schedules",
        lambda: [SimpleNamespace(produced_count=2)],
    )
    monkeypatch.setattr(
        main_window_module,
        "run_due_ops_policy_digest_schedules",
        lambda: [
            SimpleNamespace(delivered_message_count=3),
            SimpleNamespace(delivered_message_count=0),
        ],
    )

    window = main_window_module.MainWindow()
    qtbot.addWidget(window)
    monkeypatch.setattr(
        window._layout_manager.log_card,
        "append",
        lambda message, level="INFO": logs.append((message, level)),
    )

    assert window._ops_policy_schedule_timer is not None
    assert window._ops_policy_schedule_timer.isActive() is True

    window._run_due_ops_policy_schedules_background()

    expected = (
        "\u7b56\u7565\u7f16\u6392\u81ea\u52a8\u8fd0\u884c\u5b8c\u6210\uff1a\u89e6\u53d1 1 \u6761\u6267\u884c\u6392\u7a0b\uff0c\u547d\u4e2d 2 \u6761\u6267\u884c\uff1b\u89e6\u53d1 2 \u6761\u62a5\u544a\u6392\u7a0b\uff0c\u751f\u6210 2 \u4efd\u62a5\u544a\uff0c\u6295\u9012\u6d88\u606f\u4e2d\u5fc3 3 \u6761\u3002",
        "OK",
    )
    qtbot.waitUntil(
        lambda: bool(notifications) and window._ops_policy_schedule_thread is None,
        timeout=5000,
    )
    assert notifications[-1] == expected
    assert logs[-1] == expected
    assert window._ops_policy_schedule_running is False
    window.close()


def test_main_window_startup_health_warning_opens_health_center(qtbot, monkeypatch):
    _stub_health_page(monkeypatch)
    notifications = []
    monkeypatch.setattr(
        main_window_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )
    monkeypatch.setattr(
        main_window_module,
        "collect_project_health",
        lambda: [
            HealthCheckResult("配置路径", STATUS_WARN, "深度模型缺失"),
            HealthCheckResult("Python 环境", STATUS_OK, "解释器可用"),
        ],
    )

    window = main_window_module.MainWindow()
    qtbot.addWidget(window)

    window._run_startup_health_check()
    qtbot.waitUntil(
        lambda: window._startup_health_thread is None and bool(notifications),
        timeout=5000,
    )

    assert notifications[-1] == ("启动自检发现 1 项提醒，已打开项目健康中心。", "WARN")
    assert window.nav_bar._buttons["project_health"].isChecked() is True
    assert (
        window._layout_manager._stacked.currentWidget()
        is window._layout_manager.project_health_page
    )
    assert [
        result.name for result in window._layout_manager.project_health_page._results
    ] == ["配置路径", "Python 环境"]
    assert window._layout_manager.project_health_page._health_refresh_thread is None
    window.close()


def test_main_window_startup_health_failure_uses_error_prompt(qtbot, monkeypatch):
    _stub_health_page(monkeypatch)
    notifications = []
    monkeypatch.setattr(
        main_window_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )
    monkeypatch.setattr(
        main_window_module,
        "collect_project_health",
        lambda: [
            HealthCheckResult("文本编码", STATUS_FAIL, "发现乱码"),
            HealthCheckResult("配置路径", STATUS_WARN, "模型路径缺失"),
        ],
    )

    window = main_window_module.MainWindow()
    qtbot.addWidget(window)

    window._run_startup_health_check()
    qtbot.waitUntil(
        lambda: window._startup_health_thread is None and bool(notifications),
        timeout=5000,
    )

    assert notifications[-1] == (
        "启动自检发现 1 项异常、1 项提醒，已打开项目健康中心。",
        "ERROR",
    )
    assert window.nav_bar._buttons["project_health"].isChecked() is True
    window.close()


def test_main_window_startup_health_ok_stays_on_home(qtbot, monkeypatch):
    _stub_health_page(monkeypatch)
    notifications = []
    monkeypatch.setattr(
        main_window_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )
    monkeypatch.setattr(
        main_window_module,
        "collect_project_health",
        lambda: [
            HealthCheckResult("Python 环境", STATUS_OK, "解释器可用"),
        ],
    )

    window = main_window_module.MainWindow()
    qtbot.addWidget(window)

    window._run_startup_health_check()
    qtbot.waitUntil(lambda: window._startup_health_thread is None, timeout=5000)

    assert notifications == []
    assert (
        window._layout_manager._stacked.currentWidget()
        is window._layout_manager._dashboard_page
    )
    health_page = window._layout_manager.project_health_page
    assert health_page._results[0].detail == "解释器可用"
    assert health_page._health_refresh_thread is None
    window.close()


def test_main_window_home_shows_empty_state_guidance(qtbot, monkeypatch):
    _stub_health_page(monkeypatch)

    window = main_window_module.MainWindow()
    qtbot.addWidget(window)

    title = window.findChild(QLabel, "HomeEmptyStateTitle")
    detail = window.findChild(QLabel, "HomeEmptyStateDetail")

    assert title is not None
    assert title.text()
    assert detail is not None
    assert detail.text()
    window.close()


def test_main_window_home_cards_do_not_overlap_at_minimum_size(qtbot, monkeypatch):
    _stub_health_page(monkeypatch)

    window = main_window_module.MainWindow()
    qtbot.addWidget(window)
    window.resize(1280, 820)
    window.show()
    qtbot.wait(300)

    layout_manager = window._layout_manager
    cards = {
        "video": layout_manager.video_card,
        "stats": layout_manager.stats_card,
        "hardware": layout_manager.hardware_card,
        "class_filter": layout_manager.class_filter_card,
        "chart": layout_manager.chart_card,
        "log": layout_manager.log_card,
        "model_info": layout_manager.model_info_card,
    }
    rects = {
        name: QRect(card.mapTo(window, QPoint(0, 0)), card.size())
        for name, card in cards.items()
    }

    for left_name, left_rect in rects.items():
        for right_name, right_rect in rects.items():
            if left_name >= right_name:
                continue
            assert not left_rect.intersects(right_rect), (
                f"{left_name} overlaps {right_name}"
            )

    window.close()


def test_main_window_dataset_navigation_does_not_open_legacy_modal_dialog():
    calls = []

    class _DummyLayout:
        def switch_page(self, page_id):
            calls.append(("switch", page_id))

    class _DummyWindow:
        def __init__(self):
            self._layout_manager = _DummyLayout()

        def open_dialog_by_name(self, name):
            calls.append(("dialog", name))

    main_window_module.MainWindow._on_page_changed(_DummyWindow(), "dataset")

    assert calls == [("switch", "dataset")]


def test_main_window_trained_model_sync_refreshes_control_bar_and_validate_page(
    qtbot, monkeypatch
):
    _stub_health_page(monkeypatch)

    window = main_window_module.MainWindow()
    qtbot.addWidget(window)

    refreshed = []
    validate_forces = []
    logs = []

    class _ValidatePage:
        def refresh_preferred_model_path(self, *, force: bool = False):
            validate_forces.append(force)

    monkeypatch.setattr(
        window.control_bar, "refresh_model_list", lambda: refreshed.append(True)
    )
    monkeypatch.setattr(
        window._layout_manager.log_card,
        "append",
        lambda message, level="INFO": logs.append((message, level)),
    )
    window._layout_manager._pages["validate"] = _ValidatePage()

    window._on_trained_model_synced("yolov8/weights/shape3_best.pt")

    assert refreshed == [True]
    assert validate_forces == [True]
    assert logs[-1] == ("训练模型已同步到统一目录: shape3_best.pt", "OK")
    window.close()


def test_main_window_project_health_archive_refreshes_control_bar_and_validate_page(
    qtbot, monkeypatch
):
    _stub_health_page(monkeypatch)

    window = main_window_module.MainWindow()
    qtbot.addWidget(window)

    refreshed = []
    validate_forces = []
    model_library_refreshes = []
    logs = []

    class _ValidatePage:
        def refresh_preferred_model_path(self, *, force: bool = False):
            validate_forces.append(force)

    class _ModelLibraryPage:
        def _refresh_models(self, show_toast: bool = False, *, preferred_path=None):
            model_library_refreshes.append((show_toast, preferred_path))

    monkeypatch.setattr(
        window.control_bar, "refresh_model_list", lambda: refreshed.append(True)
    )
    monkeypatch.setattr(
        window._layout_manager.log_card,
        "append",
        lambda message, level="INFO": logs.append((message, level)),
    )
    window._layout_manager._pages["validate"] = _ValidatePage()
    window._layout_manager._pages["model_library"] = _ModelLibraryPage()

    window._on_project_health_model_assets_updated(
        [
            "yolov8/weights/shape4_best.pt",
            "yolov8/weights/shape2_best.pt",
        ]
    )

    assert refreshed == [True]
    assert validate_forces == [False]
    assert model_library_refreshes == [(False, None)]
    assert logs[-1] == ("历史训练模型归档完成: 2 个文件已进入统一模型目录", "OK")
    window.close()


def test_main_window_model_library_activation_refreshes_page():
    calls = []

    class _DummyLayout:
        def switch_page(self, page_id):
            calls.append(("switch", page_id))

    class _DummyWindow:
        def __init__(self):
            self._layout_manager = _DummyLayout()

        def _ensure_model_library_signal_connected(self):
            calls.append(("ensure", "model_library"))

        def _refresh_model_library_page(self):
            calls.append(("refresh", "model_library"))

    main_window_module.MainWindow._on_page_changed(_DummyWindow(), "model_library")

    assert calls == [
        ("switch", "model_library"),
        ("ensure", "model_library"),
        ("refresh", "model_library"),
    ]


def test_main_window_model_library_first_activation_keeps_constructor_refresh():
    calls = []

    class _DummyLayout:
        def __init__(self):
            self._pages = {}

        def get_loaded_page(self, page_id):
            return self._pages.get(page_id)

        def switch_page(self, page_id):
            calls.append(("switch", page_id))
            self._pages.setdefault(page_id, object())

    class _DummyWindow:
        def __init__(self):
            self._layout_manager = _DummyLayout()

        def _ensure_model_library_signal_connected(self):
            calls.append(("ensure", "model_library"))

        def _refresh_model_library_page(self):
            calls.append(("refresh", "model_library"))

    window = _DummyWindow()
    main_window_module.MainWindow._on_page_changed(window, "model_library")
    main_window_module.MainWindow._on_page_changed(window, "model_library")

    assert calls == [
        ("switch", "model_library"),
        ("ensure", "model_library"),
        ("switch", "model_library"),
        ("ensure", "model_library"),
        ("refresh", "model_library"),
    ]


def test_main_window_project_health_activation_refreshes_page():
    calls = []

    class _DummyLayout:
        def switch_page(self, page_id):
            calls.append(("switch", page_id))

    class _DummyWindow:
        def __init__(self):
            self._layout_manager = _DummyLayout()

        def _ensure_project_health_model_sync_connected(self):
            calls.append(("ensure", "project_health"))

        def _refresh_project_health_page(self):
            calls.append(("refresh", "project_health"))

    main_window_module.MainWindow._on_page_changed(_DummyWindow(), "project_health")

    assert calls == [
        ("switch", "project_health"),
        ("ensure", "project_health"),
        ("refresh", "project_health"),
    ]


def test_main_window_model_library_prediction_default_refreshes_control_bar():
    refreshed = []
    changed = []
    logs = []

    class _DummyControlBar:
        def refresh_model_list(self, *args, **kwargs):
            refreshed.append(kwargs.get("preferred_model_path"))

    class _DummyLogCard:
        def append(self, message, level="INFO"):
            logs.append((message, level))

    class _DummyWindow:
        def __init__(self):
            self.control_bar = _DummyControlBar()
            self._layout_manager = type("_Layout", (), {"log_card": _DummyLogCard()})()

        def _on_model_changed(self, text):
            changed.append(text)

    window = _DummyWindow()
    main_window_module.MainWindow._on_model_library_prediction_default_changed(
        window,
        "yolov8/weights/shape6_best.pt",
    )

    assert refreshed == ["yolov8/weights/shape6_best.pt"]
    assert changed == ["yolov8/weights/shape6_best.pt"]
    assert logs[-1] == ("推理默认模型已切换: shape6_best.pt", "OK")


def test_main_window_model_library_training_default_refreshes_validate_page():
    refreshed = []
    validate_forces = []
    logs = []

    class _DummyControlBar:
        def refresh_model_list(self, *args, **kwargs):
            refreshed.append(True)

    class _DummyLogCard:
        def append(self, message, level="INFO"):
            logs.append((message, level))

    class _DummyWindow:
        def __init__(self):
            self.control_bar = _DummyControlBar()
            self._layout_manager = type("_Layout", (), {"log_card": _DummyLogCard()})()

        def _refresh_validate_page_preferred_model(self, *, force: bool = False):
            validate_forces.append(force)

    window = _DummyWindow()
    main_window_module.MainWindow._on_model_library_training_default_changed(
        window,
        "yolov8/weights/manual_custom.pt",
    )

    assert refreshed == [True]
    assert validate_forces == [True]
    assert logs[-1] == ("训练默认模型已切换: manual_custom.pt", "OK")


def test_main_window_model_library_assets_updated_refreshes_control_bar_and_validate_page():
    refreshed = []
    validate_forces = []
    health_refreshes = []
    logs = []

    class _DummyControlBar:
        def refresh_model_list(self, *args, **kwargs):
            refreshed.append(True)

    class _DummyLogCard:
        def append(self, message, level="INFO"):
            logs.append((message, level))

    class _DummyProjectHealthPage:
        def _refresh_health(self, show_toast: bool = False):
            health_refreshes.append(show_toast)

    class _DummyWindow:
        def __init__(self):
            self.control_bar = _DummyControlBar()
            self._layout_manager = type(
                "_Layout",
                (),
                {
                    "log_card": _DummyLogCard(),
                    "_pages": {"project_health": _DummyProjectHealthPage()},
                },
            )()

        def _refresh_validate_page_preferred_model(self, *, force: bool = False):
            validate_forces.append(force)

        def _refresh_project_health_page(self):
            main_window_module.MainWindow._refresh_project_health_page(self)

    window = _DummyWindow()
    main_window_module.MainWindow._on_model_library_assets_updated(
        window,
        ["yolov8/weights/manual_custom.pt"],
    )

    assert refreshed == [True]
    assert validate_forces == [True]
    assert health_refreshes == [False]
    assert logs[-1] == ("模型库已更新: 1 个模型文件发生变更", "OK")


def test_main_window_model_change_requests_running_thread_reload(monkeypatch):
    saved = []
    reloaded = []
    info_refreshes = []
    switching = []

    monkeypatch.setattr(
        runtime_module,
        "validate_unified_model_path",
        lambda model_path: SimpleNamespace(
            ok=True,
            model_path=model_path,
            resolved_path=None,
            error="",
        ),
    )

    class _DummyConfig:
        def set_model_path(self, model_path):
            saved.append(("set", model_path))

        def save(self):
            saved.append(("save", None))

    class _DummyCombo:
        def currentData(self):
            return "yolov8/weights/runtime_best.pt"

    class _DummyControlBar:
        def __init__(self):
            self._model_combo = _DummyCombo()

        def set_model_switching(self, active, model_path=None):
            switching.append((active, model_path))

    class _DummyModelInfoCard:
        def _load_static_info(self):
            info_refreshes.append(True)

    class _DummyThread:
        def isRunning(self):
            return True

        def request_model_reload(self, model_path):
            reloaded.append(model_path)

    class _DummyWindow:
        def __init__(self):
            self.control_bar = _DummyControlBar()
            self._config = _DummyConfig()
            self._video_thread = _DummyThread()
            self._layout_manager = type(
                "_Layout",
                (),
                {"model_info_card": _DummyModelInfoCard()},
            )()

    main_window_module.MainWindow._on_model_changed(_DummyWindow(), "runtime_best.pt")

    assert saved == [
        ("set", "yolov8/weights/runtime_best.pt"),
        ("save", None),
    ]
    assert info_refreshes == [True]
    assert reloaded == ["yolov8/weights/runtime_best.pt"]
    assert switching == [(True, "yolov8/weights/runtime_best.pt")]


def test_main_window_model_change_rejects_invalid_model_before_save(monkeypatch):
    saved = []
    reloaded = []
    logs = []
    toasts = []
    refreshed = []
    info_refreshes = []
    switching = []
    audits = []

    monkeypatch.setattr(
        runtime_module,
        "new_model_switch_operation_id",
        lambda: "validation-switch",
    )
    monkeypatch.setattr(
        runtime_module,
        "record_model_switch_audit",
        lambda **kwargs: audits.append(kwargs) or True,
    )

    monkeypatch.setattr(
        runtime_module,
        "validate_unified_model_path",
        lambda model_path: SimpleNamespace(
            ok=False,
            model_path=model_path,
            resolved_path=None,
            error="模型文件不存在",
        ),
    )

    class _DummyConfig:
        def get_model_path(self):
            return "yolov8/weights/old.pt"

        def set_model_path(self, model_path):
            saved.append(("set", model_path))

        def save(self):
            saved.append(("save", None))

    class _DummyCombo:
        def currentData(self):
            return "yolov8/weights/missing.pt"

    class _DummyControlBar:
        def __init__(self):
            self._model_combo = _DummyCombo()

        def refresh_model_list(self, *, preferred_model_path=None):
            refreshed.append(preferred_model_path)

        def set_model_switching(self, active, model_path=None):
            switching.append((active, model_path))

    class _DummyModelInfoCard:
        def _load_static_info(self):
            info_refreshes.append(True)

    class _DummyLogCard:
        def append(self, message, level="INFO"):
            logs.append((message, level))

    class _DummyThread:
        def isRunning(self):
            return True

        def request_model_reload(self, model_path):
            reloaded.append(model_path)

    class _DummyWindow:
        def __init__(self):
            self.control_bar = _DummyControlBar()
            self._config = _DummyConfig()
            self._video_thread = _DummyThread()
            self._layout_manager = type(
                "_Layout",
                (),
                {
                    "log_card": _DummyLogCard(),
                    "model_info_card": _DummyModelInfoCard(),
                },
            )()

        def _show_runtime_toast(self, message, level, toast_name):
            toasts.append((message, level, toast_name))

    main_window_module.MainWindow._on_model_changed(_DummyWindow(), "missing.pt")

    assert saved == []
    assert reloaded == []
    assert refreshed == ["yolov8/weights/old.pt"]
    assert info_refreshes == [True]
    assert switching == [(False, None)]
    assert logs == [("模型切换已取消: missing.pt (模型文件不存在)", "WARN")]
    assert toasts == [
        ("模型切换已取消: missing.pt (模型文件不存在)", "WARN", "warning")
    ]
    assert audits == [
        {
            "operation_id": "validation-switch",
            "status": "validation_rejected",
            "requested_model": "yolov8/weights/missing.pt",
            "previous_model": "yolov8/weights/old.pt",
            "restored_model": "",
            "error": "模型文件不存在",
            "runtime_active": True,
        }
    ]


def test_main_window_runtime_model_reload_audit_lifecycle(monkeypatch):
    audits = []
    reloads = []
    switching = []
    monkeypatch.setattr(
        runtime_module,
        "new_model_switch_operation_id",
        lambda: "runtime-switch-001",
    )
    monkeypatch.setattr(
        runtime_module,
        "record_model_switch_audit",
        lambda **kwargs: audits.append(kwargs) or True,
    )

    class _DummyThread:
        active_model_path = "weights/old.pt"

        def isRunning(self):
            return True

        def request_model_reload(self, model_path):
            reloads.append(model_path)

    class _DummyControlBar:
        def set_model_switching(self, active, model_path=None):
            switching.append((active, model_path))

    class _DummyWindow:
        def __init__(self):
            self._video_thread = _DummyThread()
            self.control_bar = _DummyControlBar()
            self._layout_manager = type("_Layout", (), {})()

    window = _DummyWindow()
    main_window_module.MainWindow._request_runtime_model_reload(
        window,
        "weights/new.pt",
        "weights/old.pt",
    )
    main_window_module.MainWindow._on_runtime_model_reload_succeeded(
        window,
        "weights/new.pt",
    )

    assert reloads == ["weights/new.pt"]
    assert switching == [(True, "weights/new.pt"), (False, None)]
    assert [entry["status"] for entry in audits] == ["requested", "succeeded"]
    assert {entry["operation_id"] for entry in audits} == {"runtime-switch-001"}
    assert all(entry["previous_model"] == "weights/old.pt" for entry in audits)
    assert window._model_switch_audit_context is None


def test_main_window_runtime_model_reload_failure_audit_keeps_correlation(monkeypatch):
    audits = []
    saved = []
    monkeypatch.setattr(
        runtime_module,
        "new_model_switch_operation_id",
        lambda: "runtime-switch-failed",
    )
    monkeypatch.setattr(
        runtime_module,
        "record_model_switch_audit",
        lambda **kwargs: audits.append(kwargs) or True,
    )

    class _DummyThread:
        active_model_path = "weights/old.pt"

        def isRunning(self):
            return True

        def request_model_reload(self, model_path):
            return None

    class _DummyConfig:
        def set_model_path(self, model_path):
            saved.append(("set", model_path))

        def save(self):
            saved.append(("save", None))

    class _DummyControlBar:
        def set_model_switching(self, active, model_path=None):
            return None

        def refresh_model_list(self, *, preferred_model_path=None):
            return None

    class _DummyWindow:
        def __init__(self):
            self._video_thread = _DummyThread()
            self._config = _DummyConfig()
            self.control_bar = _DummyControlBar()
            self._layout_manager = type("_Layout", (), {})()

    window = _DummyWindow()
    main_window_module.MainWindow._request_runtime_model_reload(
        window,
        "weights/broken.pt",
        "weights/old.pt",
    )
    main_window_module.MainWindow._on_runtime_model_reload_failed(
        window,
        "weights/broken.pt",
        "weights/old.pt",
        "load failed",
    )

    assert [entry["status"] for entry in audits] == ["requested", "failed"]
    assert {entry["operation_id"] for entry in audits} == {"runtime-switch-failed"}
    assert audits[-1]["restored_model"] == "weights/old.pt"
    assert audits[-1]["error"] == "load failed"
    assert saved == [("set", "weights/old.pt"), ("save", None)]
    assert window._model_switch_audit_context is None


def test_main_window_runtime_model_reload_interruption_is_audited(monkeypatch):
    audits = []
    monkeypatch.setattr(
        runtime_module,
        "record_model_switch_audit",
        lambda **kwargs: audits.append(kwargs) or True,
    )

    class _DummyWindow:
        _model_switch_audit_context = runtime_module.ModelSwitchAuditContext(
            operation_id="runtime-switch-interrupted",
            requested_model="weights/new.pt",
            previous_model="weights/old.pt",
            runtime_active=True,
        )

    window = _DummyWindow()
    main_window_module.MainWindow._interrupt_runtime_model_switch_audit(
        window,
        "inference thread stopped",
    )

    assert audits[0]["operation_id"] == "runtime-switch-interrupted"
    assert audits[0]["status"] == "interrupted"
    assert audits[0]["error"] == "inference thread stopped"
    assert window._model_switch_audit_context is None


def test_main_window_model_audit_distinguishes_configured_and_unchanged(monkeypatch):
    audits = []
    monkeypatch.setattr(
        runtime_module,
        "new_model_switch_operation_id",
        lambda: "runtime-switch-terminal",
    )
    monkeypatch.setattr(
        runtime_module,
        "record_model_switch_audit",
        lambda **kwargs: audits.append(kwargs) or True,
    )

    class _DummyThread:
        def __init__(self, running, active_model_path=""):
            self._running = running
            self.active_model_path = active_model_path

        def isRunning(self):
            return self._running

        def request_model_reload(self, model_path):
            raise AssertionError("terminal audit states must not request a reload")

    class _DummyWindow:
        def __init__(self, thread):
            self._video_thread = thread

    main_window_module.MainWindow._request_runtime_model_reload(
        _DummyWindow(_DummyThread(False)),
        "weights/new.pt",
        "weights/old.pt",
    )
    main_window_module.MainWindow._request_runtime_model_reload(
        _DummyWindow(_DummyThread(True, "weights/new.pt")),
        "weights/new.pt",
        "weights/new.pt",
    )

    assert [entry["status"] for entry in audits] == ["configured", "unchanged"]
    assert audits[0]["runtime_active"] is False
    assert audits[1]["runtime_active"] is True


def test_main_window_runtime_model_reload_success_feedback():
    logs = []
    toasts = []
    switching = []

    class _DummyLogCard:
        def append(self, message, level="INFO"):
            logs.append((message, level))

    class _DummyWindow:
        def __init__(self):
            self.control_bar = type(
                "_ControlBar",
                (),
                {
                    "set_model_switching": lambda _self, active, model_path=None: (
                        switching.append((active, model_path))
                    )
                },
            )()
            self._layout_manager = type("_Layout", (), {"log_card": _DummyLogCard()})()

        def _show_runtime_toast(self, message, level, toast_name):
            toasts.append((message, level, toast_name))

    main_window_module.MainWindow._on_runtime_model_reload_succeeded(
        _DummyWindow(),
        "yolov8/weights/runtime_best.pt",
    )

    assert logs == [("推理模型已切换: runtime_best.pt", "OK")]
    assert toasts == [("推理模型已切换: runtime_best.pt", "OK", "success")]
    assert switching == [(False, None)]


def test_main_window_runtime_model_reload_failure_restores_default_and_feedback():
    saved = []
    refreshed = []
    info_refreshes = []
    logs = []
    toasts = []
    switching = []

    class _DummyConfig:
        def set_model_path(self, model_path):
            saved.append(("set", model_path))

        def save(self):
            saved.append(("save", None))

    class _DummyControlBar:
        def refresh_model_list(self, *, preferred_model_path=None):
            refreshed.append(preferred_model_path)

        def set_model_switching(self, active, model_path=None):
            switching.append((active, model_path))

    class _DummyModelInfoCard:
        def _load_static_info(self):
            info_refreshes.append(True)

    class _DummyLogCard:
        def append(self, message, level="INFO"):
            logs.append((message, level))

    class _DummyWindow:
        def __init__(self):
            self._config = _DummyConfig()
            self.control_bar = _DummyControlBar()
            self._layout_manager = type(
                "_Layout",
                (),
                {
                    "log_card": _DummyLogCard(),
                    "model_info_card": _DummyModelInfoCard(),
                },
            )()

        def _show_runtime_toast(self, message, level, toast_name):
            toasts.append((message, level, toast_name))

    main_window_module.MainWindow._on_runtime_model_reload_failed(
        _DummyWindow(),
        "yolov8/weights/broken.pt",
        "yolov8/weights/old.pt",
        "load boom",
    )

    assert saved == [
        ("set", "yolov8/weights/old.pt"),
        ("save", None),
    ]
    assert refreshed == ["yolov8/weights/old.pt"]
    assert info_refreshes == [True]
    assert logs == [("模型切换失败，已恢复: old.pt (broken.pt: load boom)", "WARN")]
    assert toasts == [
        ("模型切换失败，已恢复: old.pt (broken.pt: load boom)", "WARN", "warning")
    ]
    assert switching == [(False, None)]


def test_main_window_thread_finished_unlocks_model_switching():
    switching = []
    cleared = []

    class _DummyControlBar:
        def force_stop_ui(self):
            return None

        def force_stop_record_ui(self):
            return None

        def set_model_switching(self, active, model_path=None):
            switching.append((active, model_path))

    class _DummyLayout:
        def __init__(self):
            self.video_card = type(
                "_VideoCard", (), {"clear": lambda _self: cleared.append(True)}
            )()
            self.log_card = type(
                "_LogCard", (), {"append": lambda *_args, **_kwargs: None}
            )()

        def set_inference_mode(self, enabled):
            return None

    class _DummyRecorder:
        is_recording = False

        def stop_recording(self):
            return None

    class _DummyThread:
        source = "camera-0"

    class _DummyWindow:
        def __init__(self):
            self._video_thread = _DummyThread()
            self.control_bar = _DummyControlBar()
            self._layout_manager = _DummyLayout()
            self._recorder = _DummyRecorder()
            self._tray = None

        def _disable_vlm_live_mode(self):
            return None

        def _cleanup_alert_overlay(self):
            return None

        def _show_runtime_toast(self, *args, **kwargs):
            return None

        def _cleanup_video_thread(self, thread=None):
            self._video_thread = None

    window = _DummyWindow()
    main_window_module.MainWindow._on_thread_finished(window)

    assert switching == [(False, None)]
    assert cleared == [True]
    assert window._video_thread is None


def test_main_window_inference_stats_feed_bi_and_production_dashboard(
    qtbot, monkeypatch
):
    _stub_health_page(monkeypatch)
    captured_thread = {}

    class _Signal:
        def __init__(self):
            self._slots = []

        def connect(self, slot):
            self._slots.append(slot)

        def emit(self, *args):
            for slot in list(self._slots):
                slot(*args)

    class _FakeVideoThread:
        def __init__(self, parent=None):
            self.frame_ready = _Signal()
            self.stats_updated = _Signal()
            self.status_changed = _Signal()
            self.error_occurred = _Signal()
            self.finished = _Signal()
            self.source = None
            self._running = False
            captured_thread["thread"] = self

        def set_source(self, source):
            self.source = source

        def start(self):
            self._running = True

        def isRunning(self):
            return self._running

        def stop(self):
            self._running = False

        def wait(self, timeout=0):
            return True

    class _FakeAlert:
        def check(self, stats):
            return None

    monkeypatch.setattr(main_window_module, "VideoThread", _FakeVideoThread)
    monkeypatch.setattr(
        main_window_module, "AlertOverlay", lambda *args, **kwargs: _FakeAlert()
    )
    monkeypatch.setattr(
        main_window_module.ToastNotification,
        "show_message",
        lambda *args, **kwargs: None,
    )

    window = main_window_module.MainWindow()
    qtbot.addWidget(window)
    bi_stats = []
    dashboard_stats = []
    guard_stats = []

    class _StatsConsumer:
        def __init__(self, sink):
            self._sink = sink

        def feed_stats(self, stats, cam_id=0):
            self._sink.append((stats, cam_id))

    class _VLMPage:
        def feed_pixmap(self, pixmap):
            self.pixmap = pixmap

        def set_live_mode(self, enabled):
            self.live_mode = enabled

    window._layout_manager._pages["bi_dashboard"] = _StatsConsumer(bi_stats)
    window._layout_manager._pages["production_dashboard"] = _StatsConsumer(
        dashboard_stats
    )
    window._layout_manager._pages["runtime_guard"] = _StatsConsumer(guard_stats)
    window._layout_manager._pages["vlm"] = _VLMPage()

    window._on_start_requested("camera-0")
    captured_thread["thread"].stats_updated.emit({"fps": 21.5, "count": 4})

    assert bi_stats == [({"fps": 21.5, "count": 4}, 0)]
    assert dashboard_stats == [({"fps": 21.5, "count": 4}, 0)]
    assert guard_stats == [({"fps": 21.5, "count": 4}, 0)]
    window.close()


def test_main_window_reports_vlm_live_bridge_errors(qtbot, monkeypatch):
    _stub_health_page(monkeypatch)
    monkeypatch.setattr(
        main_window_module.ToastNotification,
        "show_message",
        lambda *args, **kwargs: None,
    )

    window = main_window_module.MainWindow()
    qtbot.addWidget(window)
    logs = []
    monkeypatch.setattr(
        window._layout_manager.log_card,
        "append",
        lambda message, level="INFO": logs.append((message, level)),
    )

    class _Signal:
        def connect(self, slot):
            self.slot = slot

    class _Thread:
        frame_ready = _Signal()

    class _BadVLMPage:
        def feed_pixmap(self, pixmap):
            return None

        def set_live_mode(self, enabled):
            raise RuntimeError("vlm boom")

    window._layout_manager._pages["vlm"] = _BadVLMPage()

    window._connect_vlm_live_bridge(_Thread())
    window._disable_vlm_live_mode()

    assert logs == [
        ("VLM 实时画面桥接失败: vlm boom", "WARN"),
        ("VLM 实时模式关闭失败: vlm boom", "WARN"),
    ]
    window.close()
