import logging
from types import SimpleNamespace

from PySide6.QtCore import QPoint, QRect
from PySide6.QtWidgets import QLabel

from yolov8.gui.main_window import window as main_window_module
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
        lambda: [SimpleNamespace(delivered_message_count=3), SimpleNamespace(delivered_message_count=0)],
    )

    window = main_window_module.MainWindow()
    qtbot.addWidget(window)
    monkeypatch.setattr(window._layout_manager.log_card, "append", lambda message, level="INFO": logs.append((message, level)))

    assert window._ops_policy_schedule_timer is not None
    assert window._ops_policy_schedule_timer.isActive() is True

    window._run_due_ops_policy_schedules_background()

    expected = (
        "\u7b56\u7565\u7f16\u6392\u81ea\u52a8\u8fd0\u884c\u5b8c\u6210\uff1a\u89e6\u53d1 1 \u6761\u6267\u884c\u6392\u7a0b\uff0c\u547d\u4e2d 2 \u6761\u6267\u884c\uff1b\u89e6\u53d1 2 \u6761\u62a5\u544a\u6392\u7a0b\uff0c\u751f\u6210 2 \u4efd\u62a5\u544a\uff0c\u6295\u9012\u6d88\u606f\u4e2d\u5fc3 3 \u6761\u3002",
        "OK",
    )
    qtbot.waitUntil(lambda: bool(notifications) and window._ops_policy_schedule_thread is None, timeout=5000)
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
    assert window._layout_manager._stacked.currentWidget() is window._layout_manager.project_health_page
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

    assert notifications[-1] == ("启动自检发现 1 项异常、1 项提醒，已打开项目健康中心。", "ERROR")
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
    assert window._layout_manager._stacked.currentWidget() is window._layout_manager._dashboard_page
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
            assert not left_rect.intersects(right_rect), f"{left_name} overlaps {right_name}"

    window.close()


def test_main_window_trained_model_sync_refreshes_control_bar_and_validate_page(qtbot, monkeypatch):
    _stub_health_page(monkeypatch)

    window = main_window_module.MainWindow()
    qtbot.addWidget(window)

    refreshed = []
    validate_forces = []
    logs = []

    class _ValidatePage:
        def refresh_preferred_model_path(self, *, force: bool = False):
            validate_forces.append(force)

    monkeypatch.setattr(window.control_bar, "refresh_model_list", lambda: refreshed.append(True))
    monkeypatch.setattr(window._layout_manager.log_card, "append", lambda message, level="INFO": logs.append((message, level)))
    window._layout_manager._pages["validate"] = _ValidatePage()

    window._on_trained_model_synced("yolov8/weights/shape3_best.pt")

    assert refreshed == [True]
    assert validate_forces == [True]
    assert logs[-1] == ("训练模型已同步到统一目录: shape3_best.pt", "OK")
    window.close()


def test_main_window_project_health_archive_refreshes_control_bar_and_validate_page(qtbot, monkeypatch):
    _stub_health_page(monkeypatch)

    window = main_window_module.MainWindow()
    qtbot.addWidget(window)

    refreshed = []
    validate_forces = []
    logs = []

    class _ValidatePage:
        def refresh_preferred_model_path(self, *, force: bool = False):
            validate_forces.append(force)

    monkeypatch.setattr(window.control_bar, "refresh_model_list", lambda: refreshed.append(True))
    monkeypatch.setattr(window._layout_manager.log_card, "append", lambda message, level="INFO": logs.append((message, level)))
    window._layout_manager._pages["validate"] = _ValidatePage()

    window._on_project_health_model_assets_updated([
        "yolov8/weights/shape4_best.pt",
        "yolov8/weights/shape2_best.pt",
    ])

    assert refreshed == [True]
    assert validate_forces == [False]
    assert logs[-1] == ("历史训练模型归档完成: 2 个文件已进入统一模型目录", "OK")
    window.close()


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
    main_window_module.MainWindow._on_model_library_assets_updated(
        window,
        ["yolov8/weights/manual_custom.pt"],
    )

    assert refreshed == [True]
    assert validate_forces == [True]
    assert logs[-1] == ("模型库已更新: 1 个模型文件发生变更", "OK")


def test_main_window_inference_stats_feed_bi_and_production_dashboard(qtbot, monkeypatch):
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
            pass

    monkeypatch.setattr(main_window_module, "VideoThread", _FakeVideoThread)
    monkeypatch.setattr(main_window_module, "AlertOverlay", lambda *args, **kwargs: _FakeAlert())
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
            pass

        def set_live_mode(self, enabled):
            pass

    window._layout_manager._pages["bi_dashboard"] = _StatsConsumer(bi_stats)
    window._layout_manager._pages["production_dashboard"] = _StatsConsumer(dashboard_stats)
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
    monkeypatch.setattr(window._layout_manager.log_card, "append", lambda message, level="INFO": logs.append((message, level)))

    class _Signal:
        def connect(self, slot):
            self.slot = slot

    class _Thread:
        frame_ready = _Signal()

    class _BadVLMPage:
        def feed_pixmap(self, pixmap):
            pass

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
