from pathlib import Path
from threading import Event
import time
from types import SimpleNamespace

import pytest

from PySide6.QtCore import Qt, QTimer

from yolov8.gui.main_window.layout_manager import LayoutManager
from yolov8.gui.utils import font_manager
from yolov8.gui.widgets import project_health_page as health_page_module
from yolov8.gui.widgets import project_health_page_checks as health_checks_module
from yolov8.gui.widgets import project_health_page_helpers as health_helpers_module
from yolov8.gui.widgets.project_health_page_installers import DepthModelInstallResult
from yolov8.gui.widgets.nav_bar import NavBar
from yolov8.utils.model_artifacts import HistoricalTrainingArchiveResult
from yolov8.utils.ppyoloe_runtime_models import (
    PPYOLOERuntimeState,
    PPYOLOERuntimeStatus,
)


def _stub_results():
    return [
        health_helpers_module.HealthCheckResult(
            "Python 环境",
            health_checks_module.STATUS_OK,
            "解释器可用",
        ),
        health_helpers_module.HealthCheckResult(
            "CUDA 状态",
            health_checks_module.STATUS_WARN,
            "未检测到 CUDA",
            "如需 GPU 推理，请检查驱动。",
        ),
    ]


def _wait_acceptance_lifecycle(qtbot, page, timeout: int = 3000) -> None:
    qtbot.waitUntil(
        lambda: page._acceptance_lifecycle_thread is None,
        timeout=timeout,
    )


class _SupportProfileStub:
    def __init__(
        self,
        version: str,
        task_label: str,
        enabled: set[str],
        reason: str = "",
        notes=None,
        family: str | None = None,
        task_type: str | None = None,
    ):
        self.family = family or version.strip().lower().replace("/", "_")
        self.version = version
        self.task_type = task_type or {
            "目标检测": "detect",
            "图像分类": "classify",
            "图像分割": "segment",
            "姿态估计": "pose",
            "旋转框": "obb",
        }.get(task_label, "")
        self.task_label = task_label
        self._enabled = set(enabled)
        self._reason = reason
        self.notes = list(notes or [])

    def capability_enabled(self, capability: str) -> bool:
        return capability in self._enabled

    def capability_reason(self, capability: str) -> str:
        return "" if capability in self._enabled else self._reason


def test_project_health_page_uses_extracted_helpers_and_sections(qtbot, monkeypatch):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )

    page = health_page_module.ProjectHealthPage()
    qtbot.addWidget(page)

    assert page is not None
    assert health_checks_module.HealthCheckResult.__module__.endswith(
        "project_health_page_checks"
    )
    assert (
        health_helpers_module.status_to_color(health_checks_module.STATUS_OK)
        == "#10B981"
    )
    assert page._build_ui.__module__.endswith("project_health_page_sections")
    assert page._build_result_table.__module__.endswith("project_health_page_sections")
    assert page._diagnostic_tabs.count() == 5
    assert page._diagnostic_tabs.tabText(0) == "诊断总览"
    assert page._diagnostic_tabs.tabText(1) == "YOLO 能力"
    assert page._diagnostic_tabs.tabText(2) == "无硬件验收"
    assert page._more_actions_btn.text() == "更多操作"
    assert [action.text() for action in page._more_actions_menu.actions()] == [
        "复制诊断摘要",
        "导出报告",
        "导出 YOLO 支持报告",
        "GUI 中文化巡检",
        "一页验收报告",
        "归档历史模型",
    ]
    assert page._check_table.rowCount() == 2
    assert page._check_table.item(0, 0).text() == "Python 环境"
    assert page._check_table.item(0, 1).text() == "正常"
    assert page._check_table.item(1, 1).text() == "提醒"
    assert page._warn_value_lbl.text() == "1"
    assert page._ppyoloe_probe_btn.text() == "验证状态"
    assert page._ppyoloe_prepare_btn.text() == "准备/修复"
    assert page._ppyoloe_cancel_btn.isEnabled() is False
    assert page._ppyoloe_status_lbl.text()


def test_project_health_page_uses_primed_results_without_recollecting(
    qtbot,
    monkeypatch,
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: pytest.fail("primed results must be reused"),
    )
    monkeypatch.setattr(
        health_page_module,
        "find_missing_config_paths",
        lambda project_root=None: [],
    )

    page = health_page_module.ProjectHealthPage(initial_results=_stub_results())
    qtbot.addWidget(page)

    assert page._check_table.rowCount() == 2
    assert page._check_table.item(0, 0).text() == "Python 环境"
    assert page._warn_value_lbl.text() == "1"
    assert page._health_refresh_thread is None


def test_project_health_page_deferred_refresh_shows_loading_and_completes(
    qtbot,
    monkeypatch,
):
    release = Event()
    collection_started = Event()

    def collect_health(project_root=None):
        collection_started.set()
        release.wait(timeout=5)
        return _stub_results()

    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        collect_health,
    )
    monkeypatch.setattr(
        health_page_module,
        "find_missing_config_paths",
        lambda project_root=None: [],
    )

    page = health_page_module.ProjectHealthPage(defer_initial_health=True)
    qtbot.addWidget(page)

    assert page._health_refresh_thread is None
    assert page._refresh_btn.isEnabled() is False
    assert page._refresh_btn.text() == "检测中..."
    assert "正在后台检查" in page._detail_text.toPlainText()

    try:
        page.show()
        qtbot.waitUntil(collection_started.is_set, timeout=3000)
        assert page._health_refresh_thread is not None
        assert page._refresh_btn.isEnabled() is False

        release.set()
        qtbot.waitUntil(
            lambda: page._health_refresh_thread is None,
            timeout=5000,
        )
    finally:
        release.set()
        page.shutdown_background_tasks(timeout_ms=5000)

    assert page._check_table.rowCount() == 2
    assert page._warn_value_lbl.text() == "1"
    assert page._refresh_btn.isEnabled() is True
    assert page._refresh_btn.text() == "重新检测"


def test_project_health_page_refresh_health_resets_status_label_style(
    qtbot, monkeypatch
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )

    page = health_page_module.ProjectHealthPage()
    qtbot.addWidget(page)
    page._status_lbl.setObjectName("StatusErrorLabel")

    page._refresh_health()

    assert page._status_lbl.objectName() == "MutedText"
    assert "有 1 项需要关注" in page._status_lbl.text()


def test_project_health_page_renders_verified_ppyoloe_status(qtbot, monkeypatch):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    page = health_page_module.ProjectHealthPage()
    qtbot.addWidget(page)
    status = PPYOLOERuntimeStatus(
        PPYOLOERuntimeState.READY,
        "D:/PaddleDetection",
        "PP-YOLOE 已验证。",
        source_available=True,
        registered=True,
        paddle_version="3.3.0",
        paddledet_commit="abcdef1234567890",
    )

    page._render_ppyoloe_runtime_status(status)

    assert page._ppyoloe_status_lbl.objectName() == "StatusSuccessLabel"
    assert "Paddle 3.3.0" in page._ppyoloe_status_lbl.text()
    assert "abcdef123456" in page._ppyoloe_status_lbl.text()


def test_project_health_page_ppyoloe_worker_start_failure_restores_controls(
    qtbot, monkeypatch
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )

    class _BrokenWorker:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("worker unavailable")

    page = health_page_module.ProjectHealthPage()
    qtbot.addWidget(page)
    monkeypatch.setattr(health_page_module, "PPYOLOERuntimeWorkerThread", _BrokenWorker)

    page._start_ppyoloe_runtime_task("inspect")

    assert page._ppyoloe_runtime_thread is None
    assert page._ppyoloe_probe_btn.isEnabled() is True
    assert page._ppyoloe_cancel_btn.isEnabled() is False
    assert page._ppyoloe_status_lbl.objectName() == "StatusErrorLabel"


def test_project_health_page_shutdown_background_tasks_releases_stopped_threads(
    qtbot, monkeypatch
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "find_missing_config_paths",
        lambda project_root=None: [],
    )

    class _FakeThread:
        def __init__(self):
            self.interruption_requested = False
            self.quit_requested = False
            self.wait_calls = []
            self.running = True

        def isRunning(self):
            return self.running

        def requestInterruption(self):
            self.interruption_requested = True

        def quit(self):
            self.quit_requested = True

        def wait(self, timeout_ms):
            self.wait_calls.append(timeout_ms)
            self.running = False
            return True

    page = health_page_module.ProjectHealthPage()
    qtbot.addWidget(page)
    thread_attrs = (
        "_health_refresh_thread",
        "_depth_install_thread",
        "_archive_models_thread",
        "_field_diagnostics_thread",
        "_ecosystem_smoke_thread",
    )
    threads = [_FakeThread() for _ in thread_attrs]
    for attr_name, thread in zip(thread_attrs, threads, strict=True):
        setattr(page, attr_name, thread)

    stopped = page.shutdown_background_tasks(timeout_ms=37)

    assert stopped is True
    for attr_name, thread in zip(thread_attrs, threads, strict=True):
        assert thread.interruption_requested is True
        assert thread.quit_requested is True
        assert thread.wait_calls == [37]
        assert getattr(page, attr_name) is None


def test_project_health_page_shutdown_background_tasks_retains_thread_after_timeout(
    qtbot, monkeypatch
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "find_missing_config_paths",
        lambda project_root=None: [],
    )

    class _StillRunningThread:
        def __init__(self):
            self.wait_calls = []

        def isRunning(self):
            return True

        def requestInterruption(self):
            pass

        def quit(self):
            pass

        def wait(self, timeout_ms):
            self.wait_calls.append(timeout_ms)
            return False

    page = health_page_module.ProjectHealthPage()
    qtbot.addWidget(page)
    thread = _StillRunningThread()
    page._depth_install_thread = thread

    stopped = page.shutdown_background_tasks(timeout_ms=53)

    assert stopped is False
    assert thread.wait_calls == [53]
    assert page._depth_install_thread is thread


@pytest.mark.parametrize(
    ("thread_name", "signal_name", "constructor_args", "callable_name"),
    (
        (
            "_ProjectHealthRefreshThread",
            "check_done",
            (None,),
            "collect_project_health",
        ),
        (
            "_DepthModelInstallThread",
            "install_done",
            (None, Path("models/depth.pt")),
            "install_depth_model",
        ),
        (
            "_ArchiveTrainingModelsThread",
            "archive_done",
            (None,),
            "archive_historical_training_models",
        ),
        (
            "_FieldDiagnosticsThread",
            "diagnostics_done",
            (None,),
            "collect_field_diagnostics",
        ),
        (
            "_EcosystemCapabilitySmokeThread",
            "smoke_done",
            (None,),
            "run_all_ecosystem_capability_smokes",
        ),
    ),
)
def test_project_health_worker_suppresses_result_after_interruption(
    monkeypatch,
    thread_name,
    signal_name,
    constructor_args,
    callable_name,
):
    operation_calls = []
    monkeypatch.setattr(
        health_page_module,
        callable_name,
        lambda *args, **kwargs: operation_calls.append((args, kwargs)) or object(),
    )
    thread = getattr(health_page_module, thread_name)(*constructor_args)
    interruption_checks = iter((False, True))
    monkeypatch.setattr(
        thread,
        "isInterruptionRequested",
        lambda: next(interruption_checks),
    )
    emitted_results = []
    getattr(thread, signal_name).connect(emitted_results.append)

    thread.run()

    assert len(operation_calls) == 1
    assert emitted_results == []


def test_project_health_refresh_worker_forwards_cooperative_cancellation(
    monkeypatch,
):
    collector_calls = []

    def cancellable_collector(project_root=None, *, stop_requested=None):
        collector_calls.append((project_root, stop_requested))
        return []

    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        cancellable_collector,
    )
    thread = health_page_module._ProjectHealthRefreshThread(None)
    monkeypatch.setattr(thread, "isInterruptionRequested", lambda: False)
    emitted_results = []
    thread.check_done.connect(emitted_results.append)

    thread.run()

    assert len(collector_calls) == 1
    assert collector_calls[0][0] is None
    assert callable(collector_calls[0][1])
    assert emitted_results == [[]]


@pytest.mark.parametrize(
    ("thread_name", "constructor_args", "callable_name"),
    (
        (
            "_ProjectHealthRefreshThread",
            (None,),
            "collect_project_health",
        ),
        (
            "_DepthModelInstallThread",
            (None, Path("models/depth.pt")),
            "install_depth_model",
        ),
        (
            "_ArchiveTrainingModelsThread",
            (None,),
            "archive_historical_training_models",
        ),
        (
            "_FieldDiagnosticsThread",
            (None,),
            "collect_field_diagnostics",
        ),
        (
            "_EcosystemCapabilitySmokeThread",
            (None,),
            "run_all_ecosystem_capability_smokes",
        ),
    ),
)
def test_project_health_worker_skips_operation_when_already_interrupted(
    monkeypatch,
    thread_name,
    constructor_args,
    callable_name,
):
    operation_calls = []
    monkeypatch.setattr(
        health_page_module,
        callable_name,
        lambda *args, **kwargs: operation_calls.append((args, kwargs)),
    )
    thread = getattr(health_page_module, thread_name)(*constructor_args)
    monkeypatch.setattr(thread, "isInterruptionRequested", lambda: True)

    thread.run()

    assert operation_calls == []


@pytest.mark.parametrize(
    ("thread_name", "failure_signal_name", "constructor_args", "callable_name"),
    (
        (
            "_ProjectHealthRefreshThread",
            "check_failed",
            (None,),
            "collect_project_health",
        ),
        (
            "_DepthModelInstallThread",
            "install_failed",
            (None, Path("models/depth.pt")),
            "install_depth_model",
        ),
        (
            "_ArchiveTrainingModelsThread",
            "archive_failed",
            (None,),
            "archive_historical_training_models",
        ),
        (
            "_FieldDiagnosticsThread",
            "diagnostics_failed",
            (None,),
            "collect_field_diagnostics",
        ),
        (
            "_EcosystemCapabilitySmokeThread",
            "smoke_failed",
            (None,),
            "run_all_ecosystem_capability_smokes",
        ),
    ),
)
def test_project_health_worker_suppresses_interruption_error(
    monkeypatch,
    thread_name,
    failure_signal_name,
    constructor_args,
    callable_name,
):
    def interrupted_operation(*args, **kwargs):
        raise RuntimeError("operation interrupted")

    monkeypatch.setattr(health_page_module, callable_name, interrupted_operation)
    thread = getattr(health_page_module, thread_name)(*constructor_args)
    interruption_checks = iter((False, True))
    monkeypatch.setattr(
        thread,
        "isInterruptionRequested",
        lambda: next(interruption_checks),
    )
    emitted_failures = []
    getattr(thread, failure_signal_name).connect(emitted_failures.append)

    thread.run()

    assert emitted_failures == []


def test_project_health_page_uses_global_theme_for_tab_content(qtbot, monkeypatch):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )

    page = health_page_module.ProjectHealthPage()
    qtbot.addWidget(page)

    first_tab = page._diagnostic_tabs.widget(0)
    assert page.objectName() == "ProjectHealthPage"
    assert page.styleSheet() == ""
    assert first_tab.objectName() == "HealthTabScroll"
    assert first_tab.widget().objectName() == "HealthTabContent"
    assert page._total_value_lbl.objectName() == "MetricValue"
    assert page._ok_value_lbl.objectName() == "MetricValueGreen"
    assert page._warn_value_lbl.objectName() == "MetricValueWarn"
    assert page._fail_value_lbl.objectName() == "MetricValueError"
    for label in (
        page._total_value_lbl,
        page._ok_value_lbl,
        page._warn_value_lbl,
        page._fail_value_lbl,
    ):
        assert label.styleSheet() == ""


def test_project_health_page_configures_fonts_when_instantiated_standalone(
    qtbot, monkeypatch, request
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    qapp = health_page_module.QApplication.instance()
    previous_property = qapp.property(
        font_manager.APPLICATION_FONTS_CONFIGURED_PROPERTY
    )
    request.addfinalizer(
        lambda: qapp.setProperty(
            font_manager.APPLICATION_FONTS_CONFIGURED_PROPERTY, previous_property
        )
    )
    qapp.setProperty(font_manager.APPLICATION_FONTS_CONFIGURED_PROPERTY, False)
    calls = []

    def fake_configure_application_fonts(app, point_size=10, available_families=None):
        calls.append((app, point_size, available_families))
        return app.font()

    monkeypatch.setattr(
        font_manager, "configure_application_fonts", fake_configure_application_fonts
    )

    page = health_page_module.ProjectHealthPage()
    qtbot.addWidget(page)

    assert calls == [(qapp, 10, None)]
    assert qapp.property(font_manager.APPLICATION_FONTS_CONFIGURED_PROPERTY) is True


def test_project_health_page_copy_summary_uses_chinese_text(qtbot, monkeypatch):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage()
    qtbot.addWidget(page)
    page._detail_text.setPlainText("旧报告详情")
    page._status_lbl.setText("旧错误状态")
    page._status_lbl.setObjectName("StatusErrorLabel")

    page._copy_summary()

    summary_text = page._format_summary()
    detail_text = page._detail_text.toPlainText()
    assert health_page_module.QApplication.clipboard().text() == summary_text
    assert "项目健康诊断报告" in detail_text
    assert "Python 环境" in detail_text
    assert "旧报告详情" not in detail_text
    assert page._status_lbl.text() == "诊断摘要已复制到剪贴板"
    assert page._status_lbl.objectName() == "MutedText"
    assert notifications[-1] == ("诊断摘要已复制到剪贴板", "OK")


def test_project_health_page_more_actions_drive_report_workflows(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "build_yolo_support_matrix",
        lambda: [
            _SupportProfileStub(
                "YOLO26",
                "目标检测",
                {
                    "train",
                    "validate",
                    "predict",
                    "track",
                    "export",
                    "report",
                    "leaderboard",
                    "ab_test",
                    "release",
                },
            )
        ],
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._detail_text.setPlainText("旧 UI 详情")
    page._status_lbl.setObjectName("StatusErrorLabel")

    page._more_action_entries["复制诊断摘要"].trigger()

    assert "项目健康诊断报告" in page._detail_text.toPlainText()
    assert "旧 UI 详情" not in page._detail_text.toPlainText()
    assert page._status_lbl.text() == "诊断摘要已复制到剪贴板"
    assert page._status_lbl.objectName() == "MutedText"
    assert notifications[-1] == ("诊断摘要已复制到剪贴板", "OK")

    page._more_action_entries["导出报告"].trigger()

    health_reports = list(
        (tmp_path / "runs" / "reports" / "health").glob("project_health_*.md")
    )
    assert len(health_reports) == 1
    assert "项目健康诊断报告" in page._detail_text.toPlainText()
    assert page._status_lbl.objectName() == "MutedText"
    assert notifications[-1][0].startswith("诊断报告已导出: project_health_")
    assert notifications[-1][1] == "OK"

    page._more_action_entries["导出 YOLO 支持报告"].trigger()

    support_reports = list(
        (tmp_path / "runs" / "reports" / "support").glob("yolo_support_*.md")
    )
    assert len(support_reports) == 1
    assert "YOLO 支持现状报告" in page._detail_text.toPlainText()
    assert "YOLO26" in page._detail_text.toPlainText()
    assert page._status_lbl.objectName() == "MutedText"
    assert notifications[-1][0].startswith("YOLO 支持报告已导出: yolo_support_")
    assert notifications[-1][1] == "OK"


def test_project_health_page_support_matrix_visible_in_main_panel(qtbot, monkeypatch):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "build_yolo_support_matrix",
        lambda: [
            _SupportProfileStub(
                "YOLO26",
                "目标检测",
                {
                    "train",
                    "validate",
                    "predict",
                    "track",
                    "export",
                    "report",
                    "leaderboard",
                    "ab_test",
                    "release",
                },
            ),
            _SupportProfileStub(
                "YOLOv4/Darknet",
                "目标检测",
                {"train", "validate", "report", "leaderboard"},
                reason="当前运行时缺少统一推理/导出桥接。",
            ),
        ],
    )

    page = health_page_module.ProjectHealthPage()
    qtbot.addWidget(page)

    assert page._support_table.rowCount() == 2
    assert page._support_table.columnCount() == 12
    assert page._support_table.item(0, 0).text() == "YOLO26"
    assert page._support_table.item(0, 2).text() == "支持"
    assert page._support_table.item(1, 4).text() == "灰置"
    assert "已纳入 2 个家族/任务条目" in page._support_summary_lbl.text()


def test_project_health_page_ecosystem_capability_smoke_visible_in_main_panel(
    qtbot, monkeypatch
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )

    page = health_page_module.ProjectHealthPage()
    qtbot.addWidget(page)

    page._on_ecosystem_capability_smoke_done(
        [
            SimpleNamespace(
                display_name="YOLOX",
                predict_enabled=True,
                predict_count=3,
                predict_reason="",
                track_enabled=True,
                track_ids=[1, 2],
                track_reason="",
                export_enabled=True,
                export_format="onnx",
                export_output_path="D:/tmp/yolox.onnx",
                export_reason="",
            ),
            SimpleNamespace(
                display_name="PP-YOLOE",
                predict_enabled=True,
                predict_count=2,
                predict_reason="",
                track_enabled=True,
                track_ids=[],
                track_reason="",
                export_enabled=False,
                export_format="onnx",
                export_output_path="",
                export_reason="paddle2onnx ABI 不兼容",
            ),
        ]
    )

    assert page._support_smoke_table.rowCount() == 2
    assert page._support_smoke_table.columnCount() == 5
    assert page._support_smoke_table.item(0, 0).text() == "YOLOX"
    assert page._support_smoke_table.item(0, 1).text() == "通过(3)"
    assert page._support_smoke_table.item(0, 2).text() == "通过(2)"
    assert page._support_smoke_table.item(1, 3).text() == "灰置"
    assert (
        "已完成 2 个外部生态家族的能力 Smoke" in page._support_smoke_summary_lbl.text()
    )


def test_project_health_page_ecosystem_smoke_start_resets_status_style(
    qtbot, monkeypatch
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    created_threads = []

    class _Signal:
        def connect(self, slot):
            self.slot = slot

    class _FakeEcosystemSmokeThread:
        def __init__(self, project_root, parent):
            self.smoke_done = _Signal()
            self.smoke_failed = _Signal()
            self.finished = _Signal()
            self.started = False
            created_threads.append(self)

        def start(self):
            self.started = True

    monkeypatch.setattr(
        health_page_module, "_EcosystemCapabilitySmokeThread", _FakeEcosystemSmokeThread
    )
    page = health_page_module.ProjectHealthPage()
    qtbot.addWidget(page)
    page._status_lbl.setObjectName("StatusErrorLabel")
    page._detail_text.setPlainText("旧生态 Smoke 详情")

    page._request_refresh_ecosystem_capability_smoke_panel()

    assert page._status_lbl.objectName() == "MutedText"
    assert (
        page._status_lbl.text()
        == "正在后台执行外部生态能力 Smoke，请稍候查看真实推理、跟踪、导出证明。"
    )
    assert (
        page._detail_text.toPlainText()
        == "正在后台执行外部生态能力 Smoke，请稍候查看真实推理、跟踪、导出证明。"
    )
    assert "旧生态 Smoke 详情" not in page._detail_text.toPlainText()
    assert page._support_smoke_refresh_btn.isEnabled() is False
    assert created_threads[0].started is True


def test_project_health_page_ecosystem_smoke_running_reports_warning(
    qtbot, monkeypatch
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )
    page = health_page_module.ProjectHealthPage()
    qtbot.addWidget(page)
    page._ecosystem_smoke_thread = SimpleNamespace(isRunning=lambda: True)
    page._status_lbl.setObjectName("StatusErrorLabel")
    page._detail_text.setPlainText("旧生态 Smoke 详情")

    page._request_refresh_ecosystem_capability_smoke_panel()

    assert page._status_lbl.objectName() == "StatusWarningLabel"
    assert page._status_lbl.text() == "外部生态能力 Smoke 正在运行，请稍候。"
    assert page._detail_text.toPlainText() == "外部生态能力 Smoke 正在运行，请稍候。"
    assert "旧生态 Smoke 详情" not in page._detail_text.toPlainText()
    assert notifications[-1] == ("外部生态能力 Smoke 正在运行，请稍候。", "INFO")


def test_project_health_page_ecosystem_smoke_done_updates_status(qtbot, monkeypatch):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )
    page = health_page_module.ProjectHealthPage()
    qtbot.addWidget(page)
    page._status_lbl.setObjectName("StatusErrorLabel")
    page._detail_text.setPlainText("旧生态 Smoke 详情")
    result = SimpleNamespace(
        display_name="YOLOX",
        predict_enabled=True,
        predict_count=3,
        predict_reason="",
        track_enabled=True,
        track_ids=[1],
        track_reason="",
        export_enabled=True,
        export_format="onnx",
        export_output_path="D:/tmp/yolox.onnx",
        export_reason="",
    )

    page._on_ecosystem_capability_smoke_done([result])

    assert page._status_lbl.objectName() == "MutedText"
    assert (
        page._status_lbl.text() == "外部生态能力 Smoke 已完成，健康中心已刷新运行证明。"
    )
    assert (
        page._detail_text.toPlainText()
        == "外部生态能力 Smoke 已完成，健康中心已刷新运行证明。"
    )
    assert "旧生态 Smoke 详情" not in page._detail_text.toPlainText()
    assert notifications[-1] == (
        "外部生态能力 Smoke 已完成，健康中心已刷新运行证明。",
        "OK",
    )


def test_project_health_page_ecosystem_smoke_empty_result_reports_warning(
    qtbot, monkeypatch
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )
    page = health_page_module.ProjectHealthPage()
    qtbot.addWidget(page)
    page._detail_text.setPlainText("旧生态 Smoke 详情")

    page._on_ecosystem_capability_smoke_done([])

    assert page._support_smoke_table.rowCount() == 1
    assert page._support_smoke_table.item(0, 0).text() == "外部生态 Smoke"
    assert page._support_smoke_table.item(0, 1).text() == "未返回"
    assert (
        page._support_smoke_table.item(0, 4).text()
        == "Smoke 已完成，但没有返回任何能力结果。"
    )
    assert (
        page._support_smoke_summary_lbl.text()
        == "外部生态能力 Smoke 已执行，但没有返回任何能力结果。"
    )
    assert page._status_lbl.objectName() == "StatusWarningLabel"
    assert (
        page._status_lbl.text() == "外部生态能力 Smoke 已执行，但没有返回任何能力结果。"
    )
    assert (
        page._detail_text.toPlainText()
        == "外部生态能力 Smoke 已执行，但没有返回任何能力结果。"
    )
    assert "旧生态 Smoke 详情" not in page._detail_text.toPlainText()
    assert notifications[-1] == (
        "外部生态能力 Smoke 已执行，但没有返回任何能力结果。",
        "WARN",
    )


def test_project_health_page_ecosystem_smoke_malformed_result_reports_error(
    qtbot, monkeypatch
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )
    page = health_page_module.ProjectHealthPage()
    qtbot.addWidget(page)
    page._detail_text.setPlainText("旧生态 Smoke 详情")

    page._on_ecosystem_capability_smoke_done(
        [SimpleNamespace(display_name="BrokenSmoke")]
    )

    assert page._ecosystem_smoke_results == []
    assert "BrokenSmoke 缺少字段: predict_enabled" in page._ecosystem_smoke_error
    assert page._support_smoke_table.rowCount() == 1
    assert page._support_smoke_table.item(0, 1).text() == "失败"
    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "外部生态能力 Smoke 结果解析失败" in page._status_lbl.text()
    assert "外部生态能力 Smoke 结果解析失败" in page._detail_text.toPlainText()
    assert "旧生态 Smoke 详情" not in page._detail_text.toPlainText()
    assert notifications[-1][1] == "ERROR"


def test_project_health_page_runs_field_diagnostics(qtbot, monkeypatch):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "collect_field_diagnostics",
        lambda project_root=None: [
            health_helpers_module.HealthCheckResult(
                "摄像头", health_checks_module.STATUS_OK, "摄像头可用"
            ),
            health_helpers_module.HealthCheckResult(
                "模型文件",
                health_checks_module.STATUS_WARN,
                "模型路径需要确认",
                "请到模型库设置默认模型",
            ),
        ],
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage()
    qtbot.addWidget(page)

    assert page._field_check_btn.text() == "一键实机自检"
    page._run_field_diagnostics()
    qtbot.waitUntil(
        lambda: page._field_diagnostics_thread is None and bool(notifications),
        timeout=5000,
    )

    assert page._check_table.rowCount() == 2
    assert page._check_table.item(0, 0).text() == "摄像头"
    assert page._check_table.item(1, 0).text() == "模型文件"
    assert page._warn_value_lbl.text() == "1"
    assert notifications[-1] == ("一键实机自检完成，有 1 项提醒", "WARN")


def test_project_health_page_field_diagnostics_start_resets_status_style(
    qtbot, monkeypatch
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    created_threads = []

    class _Signal:
        def connect(self, slot):
            self.slot = slot

    class _FakeFieldDiagnosticsThread:
        def __init__(self, project_root, parent):
            self.diagnostics_done = _Signal()
            self.diagnostics_failed = _Signal()
            self.finished = _Signal()
            self.started = False
            created_threads.append(self)

        def start(self):
            self.started = True

    monkeypatch.setattr(
        health_page_module, "_FieldDiagnosticsThread", _FakeFieldDiagnosticsThread
    )
    page = health_page_module.ProjectHealthPage()
    qtbot.addWidget(page)
    page._status_lbl.setObjectName("StatusErrorLabel")
    page._detail_text.setPlainText("旧实机自检详情")

    page._run_field_diagnostics()

    assert page._status_lbl.objectName() == "MutedText"
    assert (
        page._status_lbl.text()
        == "正在执行一键实机自检，摄像头、CUDA、端口和权限检测会在后台完成..."
    )
    assert (
        page._detail_text.toPlainText()
        == "正在执行一键实机自检，摄像头、CUDA、端口和权限检测会在后台完成..."
    )
    assert "旧实机自检详情" not in page._detail_text.toPlainText()
    assert page._field_check_btn.isEnabled() is False
    assert created_threads[0].started is True


def test_project_health_page_field_diagnostics_running_reports_warning(
    qtbot, monkeypatch
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )
    page = health_page_module.ProjectHealthPage()
    qtbot.addWidget(page)
    page._field_diagnostics_thread = SimpleNamespace(isRunning=lambda: True)
    page._status_lbl.setObjectName("StatusErrorLabel")
    page._detail_text.setPlainText("旧实机自检详情")

    page._run_field_diagnostics()

    assert page._status_lbl.objectName() == "StatusWarningLabel"
    assert page._status_lbl.text() == "一键实机自检正在运行，请稍候"
    assert page._detail_text.toPlainText() == "一键实机自检正在运行，请稍候"
    assert "旧实机自检详情" not in page._detail_text.toPlainText()
    assert notifications[-1] == ("一键实机自检正在运行，请稍候", "INFO")


@pytest.mark.parametrize(
    ("results", "expected_object_name", "expected_message", "expected_level"),
    (
        (
            [
                health_helpers_module.HealthCheckResult(
                    "摄像头", health_checks_module.STATUS_OK, "摄像头可用"
                )
            ],
            "MutedText",
            "一键实机自检通过，当前设备状态正常",
            "OK",
        ),
        (
            [
                health_helpers_module.HealthCheckResult(
                    "模型文件", health_checks_module.STATUS_WARN, "模型路径需要确认"
                )
            ],
            "StatusWarningLabel",
            "一键实机自检完成，有 1 项提醒",
            "WARN",
        ),
        (
            [
                health_helpers_module.HealthCheckResult(
                    "CUDA", health_checks_module.STATUS_FAIL, "CUDA 不可用"
                )
            ],
            "StatusErrorLabel",
            "一键实机自检完成，发现 1 项异常",
            "ERROR",
        ),
    ),
)
def test_project_health_page_field_diagnostics_done_updates_status(
    qtbot,
    monkeypatch,
    results,
    expected_object_name,
    expected_message,
    expected_level,
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "find_missing_config_paths",
        lambda project_root=None: [],
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )
    page = health_page_module.ProjectHealthPage()
    qtbot.addWidget(page)
    page._status_lbl.setObjectName("StatusErrorLabel")

    page._on_field_diagnostics_done(results)

    assert page._status_lbl.objectName() == expected_object_name
    assert page._status_lbl.text() == expected_message
    assert notifications[-1] == (expected_message, expected_level)


@pytest.mark.parametrize("failure_stage", ("construct", "start"))
def test_project_health_page_field_diagnostics_thread_start_failure_rolls_back(
    qtbot,
    monkeypatch,
    failure_stage,
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    class _Signal:
        def connect(self, slot):
            self.slot = slot

    class _FailingFieldDiagnosticsThread:
        def __init__(self, project_root, parent):
            if failure_stage == "construct":
                raise RuntimeError("field thread construct failed")
            self.diagnostics_done = _Signal()
            self.diagnostics_failed = _Signal()
            self.finished = _Signal()

        def start(self):
            raise RuntimeError("field thread start failed")

    monkeypatch.setattr(
        health_page_module, "_FieldDiagnosticsThread", _FailingFieldDiagnosticsThread
    )
    page = health_page_module.ProjectHealthPage()
    qtbot.addWidget(page)

    page._run_field_diagnostics()

    assert page._field_diagnostics_thread is None
    assert page._field_check_btn.isEnabled() is True
    assert page._field_check_btn.text() == "一键实机自检"
    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert f"field thread {failure_stage} failed" in page._status_lbl.text()
    assert notifications[-1][1] == "ERROR"


@pytest.mark.parametrize("failure_stage", ("construct", "start"))
def test_project_health_page_ecosystem_smoke_thread_start_failure_rolls_back(
    qtbot,
    monkeypatch,
    failure_stage,
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    class _Signal:
        def connect(self, slot):
            self.slot = slot

    class _FailingEcosystemSmokeThread:
        def __init__(self, project_root, parent):
            if failure_stage == "construct":
                raise RuntimeError("ecosystem thread construct failed")
            self.smoke_done = _Signal()
            self.smoke_failed = _Signal()
            self.finished = _Signal()

        def start(self):
            raise RuntimeError("ecosystem thread start failed")

    monkeypatch.setattr(
        health_page_module,
        "_EcosystemCapabilitySmokeThread",
        _FailingEcosystemSmokeThread,
    )
    page = health_page_module.ProjectHealthPage()
    qtbot.addWidget(page)
    page._detail_text.setPlainText("旧生态 Smoke 详情")

    page._request_refresh_ecosystem_capability_smoke_panel()

    assert page._ecosystem_smoke_thread is None
    assert page._support_smoke_refresh_btn.isEnabled() is True
    assert page._support_smoke_refresh_btn.text() == "运行能力 Smoke"
    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert f"ecosystem thread {failure_stage} failed" in page._status_lbl.text()
    assert f"ecosystem thread {failure_stage} failed" in page._detail_text.toPlainText()
    assert "旧生态 Smoke 详情" not in page._detail_text.toPlainText()
    assert notifications[-1][1] == "ERROR"


def test_project_health_page_export_report_writes_markdown(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)

    page._export_report()

    report_files = list(
        (tmp_path / "runs" / "reports" / "health").glob("project_health_*.md")
    )
    assert len(report_files) == 1
    report_text = report_files[0].read_text(encoding="utf-8")
    assert "项目健康诊断报告" in report_text
    assert "Python 环境" in report_text
    assert notifications[-1][1] == "OK"


def test_project_health_page_export_report_failure_reports_error(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "export_diagnostic_report",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("report disk locked")),
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._detail_text.setPlainText("旧项目健康诊断报告")

    page._export_report()

    detail_text = page._detail_text.toPlainText()
    assert "诊断报告导出失败" in detail_text
    assert "report disk locked" in detail_text
    assert "旧项目健康诊断报告" not in detail_text
    assert "report disk locked" in page._status_lbl.text()
    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert notifications[-1][1] == "ERROR"
    assert "report disk locked" in notifications[-1][0]


def test_project_health_page_export_report_recovers_detail_after_failure(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    export_calls = []
    report_path = (
        tmp_path / "runs" / "reports" / "health" / "project_health_recovered.md"
    )

    def flaky_export_report(*args, **kwargs):
        export_calls.append(None)
        if len(export_calls) == 1:
            raise OSError("report disk locked")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            "# 项目健康诊断报告\n\n恢复后的报告正文\n", encoding="utf-8"
        )
        return report_path

    monkeypatch.setattr(
        health_page_module, "export_diagnostic_report", flaky_export_report
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)

    page._export_report()
    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "report disk locked" in page._detail_text.toPlainText()

    page._export_report()

    detail_text = page._detail_text.toPlainText()
    assert "恢复后的报告正文" in detail_text
    assert "report disk locked" not in detail_text
    assert page._status_lbl.objectName() == "MutedText"
    assert page._status_lbl.text() == f"诊断报告已导出: {report_path}"
    assert notifications[-1] == ("诊断报告已导出: project_health_recovered.md", "OK")


def test_project_health_page_exports_yolo_support_report(qtbot, monkeypatch, tmp_path):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "build_yolo_support_matrix",
        lambda: [
            _SupportProfileStub(
                "YOLO26",
                "目标检测",
                {
                    "train",
                    "validate",
                    "predict",
                    "track",
                    "export",
                    "report",
                    "leaderboard",
                    "ab_test",
                    "release",
                },
            )
        ],
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._status_lbl.setObjectName("StatusErrorLabel")
    page._ecosystem_smoke_results = [
        SimpleNamespace(
            display_name="YOLOX",
            predict_enabled=True,
            predict_count=2,
            predict_reason="",
            track_enabled=False,
            track_ids=[],
            track_reason="跟踪未放开",
            export_enabled=True,
            export_format="onnx",
            export_output_path="D:/tmp/yolox.onnx",
            export_reason="",
        )
    ]

    page._export_yolo_support_report()

    report_files = list(
        (tmp_path / "runs" / "reports" / "support").glob("yolo_support_*.md")
    )
    assert len(report_files) == 1
    report_text = report_files[0].read_text(encoding="utf-8")
    assert "YOLO 支持现状报告" in report_text
    assert "当前机器 YOLOv4+ 支持清单" in report_text
    assert "YOLOX" in report_text
    assert "YOLO26" in page._detail_text.toPlainText()
    assert page._status_lbl.objectName() == "MutedText"
    assert notifications[-1][1] == "OK"


def test_project_health_page_export_yolo_support_report_failure_reports_error(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "export_yolo_support_report",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("support disk locked")),
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._detail_text.setPlainText("旧 YOLO 支持报告")

    page._export_yolo_support_report()

    detail_text = page._detail_text.toPlainText()
    assert "YOLO 支持报告导出失败" in detail_text
    assert "support disk locked" in detail_text
    assert "旧 YOLO 支持报告" not in detail_text
    assert "support disk locked" in page._status_lbl.text()
    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert notifications[-1][1] == "ERROR"
    assert "support disk locked" in notifications[-1][0]


def test_project_health_page_read_markdown_report_failure_uses_readable_chinese(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._detail_text.setPlainText("旧 YOLO 支持报告")

    result = page._read_markdown_report(tmp_path / "missing.md", "YOLO 支持报告")

    assert result is None
    detail_text = page._detail_text.toPlainText()
    assert "YOLO 支持报告读取失败" in detail_text
    assert "missing.md" in detail_text
    assert "旧 YOLO 支持报告" not in detail_text
    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert page._status_lbl.text().startswith("YOLO 支持报告读取失败: ")
    assert "missing.md" in page._status_lbl.text()
    assert notifications[-1][0].startswith("YOLO 支持报告读取失败: ")
    assert notifications[-1][1] == "ERROR"


def test_project_health_page_read_markdown_report_decode_failure_reports_error(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )
    broken_report = tmp_path / "broken_report.md"
    broken_report.write_bytes(b"\xff\xfe\xfa")

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._detail_text.setPlainText("旧报告详情")

    result = page._read_markdown_report(broken_report, "诊断报告")

    assert result is None
    detail_text = page._detail_text.toPlainText()
    assert "诊断报告读取失败" in detail_text
    assert "旧报告详情" not in detail_text
    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert page._status_lbl.text().startswith("诊断报告读取失败: ")
    assert notifications[-1][0].startswith("诊断报告读取失败: ")
    assert notifications[-1][1] == "ERROR"


def test_project_health_page_runs_gui_localization_and_acceptance_reports(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "run_gui_localization_audit",
        lambda project_root=None: type(
            "Report",
            (),
            {
                "markdown_path": str(tmp_path / "gui_i18n.md"),
                "issue_count": 1,
            },
        )(),
    )
    monkeypatch.setattr(
        health_page_module,
        "export_field_acceptance_report",
        lambda project_root=None: type(
            "Report",
            (),
            {
                "report_id": "acceptance_1",
                "markdown_path": str(tmp_path / "acceptance.md"),
            },
        )(),
    )
    (tmp_path / "gui_i18n.md").write_text(
        "# GUI 中文化自动巡检报告\n", encoding="utf-8"
    )
    (tmp_path / "acceptance.md").write_text(
        "# 现场运行一页交付验收报告\n", encoding="utf-8"
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert page._gui_i18n_btn.text() == "GUI 中文化巡检"
    assert page._acceptance_btn.text() == "一页验收报告"
    page._status_lbl.setObjectName("StatusErrorLabel")
    page._run_gui_localization_audit()
    assert "GUI 中文化自动巡检报告" in page._detail_text.toPlainText()
    assert page._status_lbl.objectName() == "MutedText"
    assert notifications[-1] == ("GUI 中文化巡检完成：1 项需复核", "WARN")
    page._status_lbl.setObjectName("StatusErrorLabel")
    page._export_field_acceptance_report()
    _wait_acceptance_lifecycle(qtbot, page)
    assert "现场运行一页交付验收报告" in page._detail_text.toPlainText()
    assert page._status_lbl.objectName() == "MutedText"
    assert notifications[-1] == ("现场运行一页交付验收报告已导出", "OK")


def test_project_health_page_gui_localization_audit_failure_reports_error(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: [],
    )
    monkeypatch.setattr(
        health_page_module,
        "list_gui_localization_fix_candidates",
        lambda project_root=None: [],
    )
    monkeypatch.setattr(
        health_page_module,
        "run_gui_localization_audit",
        lambda project_root=None: (_ for _ in ()).throw(
            OSError("localization scanner unavailable")
        ),
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._detail_text.setPlainText("旧 GUI 中文化巡检报告")

    page._run_gui_localization_audit()

    assert "localization scanner unavailable" in page._detail_text.toPlainText()
    assert "旧 GUI 中文化巡检报告" not in page._detail_text.toPlainText()
    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "localization scanner unavailable" in page._status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_project_health_page_build_gui_fix_candidates_resets_status_style(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: [],
    )
    candidate = SimpleNamespace(
        candidate_id="fix_1",
        file_path="yolov8/gui/widgets/sample_page.py",
        line_no=12,
        source_text="Start Export",
        suggested_text="开始导出",
        english_terms=["Start", "Export"],
        confidence=0.95,
        selected=True,
        applied=False,
    )
    monkeypatch.setattr(
        health_page_module,
        "list_gui_localization_fix_candidates",
        lambda project_root=None: [candidate],
    )
    monkeypatch.setattr(
        health_page_module,
        "build_gui_localization_fix_candidates",
        lambda **kwargs: [candidate],
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._status_lbl.setObjectName("StatusErrorLabel")

    page._build_gui_fix_candidates()

    assert page._status_lbl.objectName() == "MutedText"
    assert page._status_lbl.text() == "中文化自动修复候选已生成：1 项"
    assert notifications[-1] == ("中文化修复候选已生成：1 项", "OK")


def test_project_health_page_build_empty_gui_fix_candidates_updates_detail(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: [],
    )
    monkeypatch.setattr(
        health_page_module,
        "list_gui_localization_fix_candidates",
        lambda project_root=None: [],
    )
    monkeypatch.setattr(
        health_page_module,
        "build_gui_localization_fix_candidates",
        lambda **kwargs: [],
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._detail_text.setPlainText("旧中文化修复候选预览")

    page._build_gui_fix_candidates()

    assert page._status_lbl.objectName() == "MutedText"
    assert page._status_lbl.text() == "中文化自动修复候选已生成：0 项"
    assert page._detail_text.toPlainText() == "中文化自动修复候选已生成：0 项。"
    assert "旧中文化修复候选预览" not in page._detail_text.toPlainText()
    assert notifications[-1] == ("中文化修复候选已生成：0 项", "OK")


def test_project_health_page_build_gui_fix_candidates_failure_reports_error(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: [],
    )
    monkeypatch.setattr(
        health_page_module,
        "list_gui_localization_fix_candidates",
        lambda project_root=None: [],
    )
    monkeypatch.setattr(
        health_page_module,
        "build_gui_localization_fix_candidates",
        lambda **kwargs: (_ for _ in ()).throw(
            OSError("candidate builder unavailable")
        ),
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._detail_text.setPlainText("旧中文化修复候选预览")

    page._build_gui_fix_candidates()

    assert "candidate builder unavailable" in page._detail_text.toPlainText()
    assert "旧中文化修复候选预览" not in page._detail_text.toPlainText()
    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "candidate builder unavailable" in page._status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_project_health_page_gui_audit_stops_when_candidate_refresh_fails(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: [],
    )
    refresh_calls = []

    def list_candidates(project_root=None):
        refresh_calls.append(True)
        if len(refresh_calls) == 1:
            return []
        raise OSError("candidate refresh unavailable")

    report_path = tmp_path / "gui_i18n.md"
    report_path.write_text("# GUI 中文化自动巡检报告\n", encoding="utf-8")
    monkeypatch.setattr(
        health_page_module, "list_gui_localization_fix_candidates", list_candidates
    )
    monkeypatch.setattr(
        health_page_module,
        "run_gui_localization_audit",
        lambda project_root=None: SimpleNamespace(
            markdown_path=str(report_path), issue_count=1
        ),
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)

    page._run_gui_localization_audit()

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "candidate refresh unavailable" in page._detail_text.toPlainText()
    assert notifications[-1][1] == "ERROR"
    assert not any(
        message.startswith("GUI 中文化巡检完成") for message, _ in notifications
    )


def test_project_health_page_gui_fix_build_stops_when_candidate_refresh_fails(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: [],
    )
    candidate = SimpleNamespace(
        candidate_id="fix_1",
        file_path="yolov8/gui/widgets/sample_page.py",
        line_no=12,
        source_text="Start Export",
        suggested_text="开始导出",
        english_terms=["Start", "Export"],
        confidence=0.95,
        selected=True,
        applied=False,
    )
    refresh_calls = []

    def list_candidates(project_root=None):
        refresh_calls.append(True)
        if len(refresh_calls) == 1:
            return []
        raise OSError("candidate refresh locked")

    monkeypatch.setattr(
        health_page_module, "list_gui_localization_fix_candidates", list_candidates
    )
    monkeypatch.setattr(
        health_page_module,
        "build_gui_localization_fix_candidates",
        lambda **kwargs: [candidate],
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)

    page._build_gui_fix_candidates()

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "candidate refresh locked" in page._detail_text.toPlainText()
    assert notifications[-1][1] == "ERROR"
    assert not any(
        message.startswith("中文化修复候选已生成") for message, _ in notifications
    )


def test_project_health_page_gui_fix_apply_actions_stop_when_candidate_refresh_fails(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: [],
    )
    candidate = SimpleNamespace(
        candidate_id="fix_1",
        file_path="yolov8/gui/widgets/sample_page.py",
        line_no=12,
        source_text="Start Export",
        suggested_text="开始导出",
        english_terms=["Start", "Export"],
        confidence=0.95,
        selected=True,
        applied=False,
    )
    monkeypatch.setattr(
        health_page_module,
        "apply_gui_localization_fix_candidates",
        lambda **kwargs: [candidate],
    )

    for action_name in (
        "_apply_selected_gui_fix",
        "_apply_checked_gui_fixes",
        "_apply_all_gui_fixes",
    ):
        refresh_calls = []

        def list_candidates(
            project_root=None,
            _refresh_calls=refresh_calls,
            _action_name=action_name,
        ):
            _refresh_calls.append(True)
            if len(_refresh_calls) == 1:
                return [candidate]
            raise OSError(f"{_action_name} refresh unavailable")

        notifications = []
        monkeypatch.setattr(
            health_page_module, "list_gui_localization_fix_candidates", list_candidates
        )
        monkeypatch.setattr(
            health_page_module.ToastNotification,
            "show_message",
            lambda message, level="INFO", _notifications=notifications: (
                _notifications.append((message, level))
            ),
        )
        page = health_page_module.ProjectHealthPage(project_root=tmp_path)
        qtbot.addWidget(page)
        notifications.clear()
        health_refresh_calls = []
        page._refresh_health = lambda *args, _calls=health_refresh_calls, **kwargs: (
            _calls.append(True)
        )

        getattr(page, action_name)()

        assert health_refresh_calls == [], action_name
        assert page._status_lbl.objectName() == "StatusErrorLabel", action_name
        assert (
            f"{action_name} refresh unavailable" in page._detail_text.toPlainText()
        ), action_name
        assert notifications[-1][1] == "ERROR", action_name
        assert not any(level == "OK" for _, level in notifications), action_name


def test_project_health_page_gui_fix_actions_without_targets_report_warning(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: [],
    )
    monkeypatch.setattr(
        health_page_module,
        "list_gui_localization_fix_candidates",
        lambda project_root=None: [],
    )
    monkeypatch.setattr(
        health_page_module,
        "apply_gui_localization_fix_candidates",
        lambda **kwargs: [],
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)

    for action_name in (
        "_preview_selected_gui_fix",
        "_apply_selected_gui_fix",
        "_apply_checked_gui_fixes",
        "_apply_all_gui_fixes",
    ):
        page._status_lbl.setObjectName("StatusErrorLabel")
        page._detail_text.setPlainText("旧中文化修复详情")
        getattr(page, action_name)()

        assert page._status_lbl.objectName() == "StatusWarningLabel", action_name
        assert page._status_lbl.text() == notifications[-1][0], action_name
        assert page._detail_text.toPlainText() == notifications[-1][0], action_name
        assert "旧中文化修复详情" not in page._detail_text.toPlainText(), action_name


def test_project_health_page_gui_fix_empty_apply_results_report_warning(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: [],
    )
    candidate = SimpleNamespace(
        candidate_id="fix_1",
        file_path="yolov8/gui/widgets/sample_page.py",
        line_no=12,
        source_text="Start Export",
        suggested_text="开始导出",
        english_terms=["Start", "Export"],
        confidence=0.95,
        selected=True,
        applied=False,
    )
    monkeypatch.setattr(
        health_page_module,
        "list_gui_localization_fix_candidates",
        lambda project_root=None: [candidate],
    )
    monkeypatch.setattr(
        health_page_module,
        "apply_gui_localization_fix_candidates",
        lambda **kwargs: [],
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)

    for action_name in ("_apply_selected_gui_fix", "_apply_checked_gui_fixes"):
        page._status_lbl.setObjectName("StatusErrorLabel")
        page._detail_text.setPlainText("旧中文化修复详情")
        getattr(page, action_name)()

        assert page._status_lbl.objectName() == "StatusWarningLabel", action_name
        assert page._status_lbl.text() == notifications[-1][0], action_name
        assert page._detail_text.toPlainText() == notifications[-1][0], action_name
        assert "旧中文化修复详情" not in page._detail_text.toPlainText(), action_name
        assert notifications[-1][1] == "WARN", action_name


def test_project_health_page_gui_fix_preview_resets_status_style(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: [],
    )
    candidate = SimpleNamespace(
        candidate_id="fix_1",
        file_path="yolov8/gui/widgets/sample_page.py",
        line_no=12,
        source_text="Start Export",
        suggested_text="开始导出",
        english_terms=["Start", "Export"],
        confidence=0.95,
        selected=False,
        applied=False,
    )
    monkeypatch.setattr(
        health_page_module,
        "list_gui_localization_fix_candidates",
        lambda project_root=None: [candidate],
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._status_lbl.setObjectName("StatusErrorLabel")

    page._preview_selected_gui_fix()

    assert page._status_lbl.objectName() == "MutedText"
    assert (
        page._status_lbl.text()
        == "已预览中文化修复候选：yolov8/gui/widgets/sample_page.py:12"
    )


class _BrokenGuiFixPreviewCandidate:
    candidate_id = "fix_bad"
    file_path = "yolov8/gui/widgets/sample_page.py"
    line_no = 12
    source_text = "Start Export"
    suggested_text = "开始导出"
    confidence = 0.95
    selected = True
    applied = False

    @property
    def english_terms(self):
        raise RuntimeError("candidate preview payload unavailable")


def test_project_health_page_gui_fix_preview_failure_reports_error(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: [],
    )
    monkeypatch.setattr(
        health_page_module,
        "list_gui_localization_fix_candidates",
        lambda project_root=None: [],
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )
    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)
    malformed_candidate = _BrokenGuiFixPreviewCandidate()
    page._gui_fix_candidates = [malformed_candidate]
    page._gui_fix_combo.blockSignals(True)
    try:
        page._gui_fix_combo.addItem(
            "损坏候选", userData=malformed_candidate.candidate_id
        )
    finally:
        page._gui_fix_combo.blockSignals(False)
    page._detail_text.setPlainText("旧中文化修复候选预览")

    result = page._preview_selected_gui_fix()

    assert result is False
    assert "旧中文化修复候选预览" not in page._detail_text.toPlainText()
    assert "预览中文化修复候选失败" in page._detail_text.toPlainText()
    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert notifications[-1][1] == "ERROR"


def test_project_health_page_gui_fix_actions_stop_when_preview_fails(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: [],
    )
    candidate = _BrokenGuiFixPreviewCandidate()
    monkeypatch.setattr(
        health_page_module,
        "list_gui_localization_fix_candidates",
        lambda project_root=None: [candidate],
    )
    monkeypatch.setattr(
        health_page_module,
        "build_gui_localization_fix_candidates",
        lambda **kwargs: [candidate],
    )
    monkeypatch.setattr(
        health_page_module,
        "apply_gui_localization_fix_candidates",
        lambda **kwargs: [candidate],
    )

    for action_name in (
        "_build_gui_fix_candidates",
        "_apply_selected_gui_fix",
        "_apply_checked_gui_fixes",
    ):
        notifications = []
        monkeypatch.setattr(
            health_page_module.ToastNotification,
            "show_message",
            lambda message, level="INFO", _notifications=notifications: (
                _notifications.append((message, level))
            ),
        )
        page = health_page_module.ProjectHealthPage(project_root=tmp_path)
        qtbot.addWidget(page)
        notifications.clear()

        getattr(page, action_name)()

        assert page._status_lbl.objectName() == "StatusErrorLabel", action_name
        assert "预览中文化修复候选失败" in page._detail_text.toPlainText(), action_name
        assert notifications[-1][1] == "ERROR", action_name
        assert not any(level == "OK" for _, level in notifications), action_name


def test_project_health_page_apply_all_gui_fixes_resets_status_style(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: [],
    )
    candidate = SimpleNamespace(
        candidate_id="fix_1",
        file_path="yolov8/gui/widgets/sample_page.py",
        line_no=12,
        source_text="Start Export",
        suggested_text="开始导出",
        english_terms=["Start", "Export"],
        confidence=0.95,
        selected=True,
        applied=True,
    )
    monkeypatch.setattr(
        health_page_module,
        "list_gui_localization_fix_candidates",
        lambda project_root=None: [candidate],
    )
    monkeypatch.setattr(
        health_page_module,
        "apply_gui_localization_fix_candidates",
        lambda **kwargs: [candidate],
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._refresh_health = lambda *args, **kwargs: None
    page._status_lbl.setObjectName("StatusErrorLabel")

    page._apply_all_gui_fixes()

    assert page._status_lbl.objectName() == "MutedText"
    assert page._status_lbl.text() == "已应用 1 项中文化修复候选"
    assert notifications[-1] == ("已应用 1 项中文化修复候选", "OK")


@pytest.mark.parametrize(
    ("action_name", "expected_success_message"),
    (
        ("_apply_selected_gui_fix", "中文化修复已写回源码"),
        ("_apply_checked_gui_fixes", "已应用 1 条勾选的中文化修复候选"),
        ("_apply_all_gui_fixes", "已应用 1 项中文化修复候选"),
    ),
)
def test_project_health_page_gui_fix_apply_recovers_after_failure(
    qtbot,
    monkeypatch,
    tmp_path,
    action_name,
    expected_success_message,
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: [],
    )
    pending_candidate = SimpleNamespace(
        candidate_id="fix_1",
        file_path="yolov8/gui/widgets/sample_page.py",
        line_no=12,
        source_text="Start Export",
        suggested_text="开始导出",
        english_terms=["Start", "Export"],
        confidence=0.95,
        selected=True,
        applied=False,
    )
    applied_candidate = SimpleNamespace(
        candidate_id="fix_1",
        file_path="yolov8/gui/widgets/sample_page.py",
        line_no=12,
        source_text="Start Export",
        suggested_text="开始导出",
        english_terms=["Start", "Export"],
        confidence=0.95,
        selected=True,
        applied=True,
    )
    apply_calls = []
    latest_candidates = [pending_candidate]

    def apply_candidates(**kwargs):
        apply_calls.append(kwargs)
        if len(apply_calls) == 1:
            raise OSError(f"{action_name} apply locked")
        latest_candidates[:] = [applied_candidate]
        return [applied_candidate]

    monkeypatch.setattr(
        health_page_module,
        "list_gui_localization_fix_candidates",
        lambda project_root=None: list(latest_candidates),
    )
    monkeypatch.setattr(
        health_page_module, "apply_gui_localization_fix_candidates", apply_candidates
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._refresh_health = lambda *args, **kwargs: None
    notifications.clear()

    getattr(page, action_name)()

    assert page._status_lbl.objectName() == "StatusErrorLabel", action_name
    assert f"{action_name} apply locked" in page._status_lbl.text(), action_name
    assert f"{action_name} apply locked" in page._detail_text.toPlainText(), action_name
    assert notifications[-1][1] == "ERROR", action_name

    getattr(page, action_name)()

    detail_text = page._detail_text.toPlainText()
    assert f"{action_name} apply locked" not in detail_text, action_name
    assert page._gui_fix_table.rowCount() == 1, action_name
    assert page._gui_fix_table.item(0, 6).text() == "已应用", action_name
    assert page._gui_fix_table.item(0, 0).checkState() == Qt.CheckState.Unchecked, (
        action_name
    )
    assert page._status_lbl.objectName() == "MutedText", action_name
    assert notifications[-1] == (expected_success_message, "OK"), action_name
    if action_name == "_apply_all_gui_fixes":
        assert detail_text == "已应用 1 项中文化修复候选。"
    else:
        assert "中文化自动修复候选预览" in detail_text, action_name


def test_project_health_page_acceptance_export_failure_reports_error(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: [],
    )
    monkeypatch.setattr(
        health_page_module,
        "export_field_acceptance_report",
        lambda project_root=None: (_ for _ in ()).throw(
            OSError("report storage unavailable")
        ),
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)

    page._export_field_acceptance_report()
    _wait_acceptance_lifecycle(qtbot, page)

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "report storage unavailable" in page._status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_project_health_page_acceptance_export_recovers_after_failure(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "list_gui_localization_fix_candidates",
        lambda project_root=None: [],
    )
    markdown_path = tmp_path / "acceptance.md"
    markdown_path.write_text(
        "# 现场运行一页交付验收报告\n\n现场复验通过。\n", encoding="utf-8"
    )
    report = SimpleNamespace(
        report_id="acceptance_1",
        generated_at="2026-04-21 12:00:00",
        markdown_path=str(markdown_path),
        html_path="",
        pdf_path="",
        json_path="",
        summary="现场通过",
        signature_status="待签字",
        signed_by="",
        note="",
        archived=False,
    )
    reports = []
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: reports,
    )
    export_calls = []

    def export_report(project_root=None):
        export_calls.append(project_root)
        if len(export_calls) == 1:
            raise OSError("report storage locked")
        reports[:] = [report]
        return report

    monkeypatch.setattr(
        health_page_module, "export_field_acceptance_report", export_report
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._detail_text.setPlainText("旧验收报告预览")

    page._export_field_acceptance_report()
    _wait_acceptance_lifecycle(qtbot, page)

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "report storage locked" in page._status_lbl.text()
    assert "report storage locked" in page._detail_text.toPlainText()
    assert "旧验收报告预览" not in page._detail_text.toPlainText()
    assert notifications[-1][1] == "ERROR"

    page._export_field_acceptance_report()
    _wait_acceptance_lifecycle(qtbot, page)

    detail_text = page._detail_text.toPlainText()
    assert "report storage locked" not in detail_text
    assert "# 现场运行一页交付验收报告" in detail_text
    assert "现场复验通过" in detail_text
    assert page._status_lbl.objectName() == "MutedText"
    assert page._acceptance_reports == [report]
    assert page._acceptance_center_combo.count() == 1
    assert notifications[-1] == ("现场运行一页交付验收报告已导出", "OK")


def test_project_health_acceptance_export_keeps_event_loop_responsive(
    qtbot,
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module, "list_gui_localization_fix_candidates", lambda **_kwargs: []
    )
    markdown_path = tmp_path / "acceptance_slow.md"
    markdown_path.write_text("# 慢速验收报告\n", encoding="utf-8")
    report = SimpleNamespace(
        report_id="acceptance_slow",
        generated_at="2026-07-22 19:00:00",
        markdown_path=str(markdown_path),
        html_path="",
        pdf_path="",
        json_path="",
        summary="慢速验收",
        signature_status="待签字",
        signed_by="",
        note="",
        archived=False,
    )
    reports = []
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda **_kwargs: list(reports),
    )

    def _slow_export(*, should_cancel, progress, **_kwargs):
        deadline = time.monotonic() + 0.6
        while time.monotonic() < deadline:
            if should_cancel():
                raise InterruptedError("cancelled")
            time.sleep(0.01)
        reports[:] = [report]
        progress(100, "done")
        return report

    monkeypatch.setattr(
        health_page_module, "export_field_acceptance_report", _slow_export
    )
    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)
    timer_fired = []
    QTimer.singleShot(50, lambda: timer_fired.append(True))

    started = time.perf_counter()
    page._export_field_acceptance_report()
    handler_elapsed = time.perf_counter() - started

    assert handler_elapsed < 0.2
    qtbot.waitUntil(lambda: bool(timer_fired), timeout=1000)
    assert page._acceptance_lifecycle_thread is not None
    _wait_acceptance_lifecycle(qtbot, page)
    assert page._acceptance_reports == [report]


def test_project_health_acceptance_export_can_cancel_and_shutdown(
    qtbot,
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module, "list_field_acceptance_reports", lambda **_kwargs: []
    )
    monkeypatch.setattr(
        health_page_module, "list_gui_localization_fix_candidates", lambda **_kwargs: []
    )

    def _cancellable_export(*, should_cancel, **_kwargs):
        while not should_cancel():
            time.sleep(0.01)
        raise InterruptedError("cancelled")

    monkeypatch.setattr(
        health_page_module, "export_field_acceptance_report", _cancellable_export
    )
    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._export_field_acceptance_report()
    qtbot.waitUntil(
        lambda: (
            page._acceptance_lifecycle_thread is not None
            and page._acceptance_lifecycle_thread.isRunning()
        ),
        timeout=1000,
    )

    page._export_field_acceptance_report()
    _wait_acceptance_lifecycle(qtbot, page)
    assert "已取消" in page._status_lbl.text()
    assert page._acceptance_btn.text() == "一页验收报告"

    page._export_field_acceptance_report()
    qtbot.waitUntil(
        lambda: (
            page._acceptance_lifecycle_thread is not None
            and page._acceptance_lifecycle_thread.isRunning()
        ),
        timeout=1000,
    )
    assert page.shutdown_background_tasks(timeout_ms=1000) is True
    assert page._acceptance_lifecycle_thread is None


def test_project_health_page_acceptance_actions_without_selection_report_warning(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: [],
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)

    for action_name in (
        "_load_selected_acceptance_report",
        "_save_acceptance_report_meta",
        "_export_selected_acceptance_pdf",
        "_archive_selected_acceptance_report",
    ):
        page._status_lbl.setObjectName("StatusErrorLabel")
        getattr(page, action_name)()

        assert page._status_lbl.objectName() == "StatusWarningLabel", action_name
        assert page._status_lbl.text() == notifications[-1][0], action_name


def test_project_health_page_acceptance_no_selection_warning_clears_stale_detail(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: [],
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    for action_name in (
        "_load_selected_acceptance_report",
        "_save_acceptance_report_meta",
        "_export_selected_acceptance_pdf",
        "_archive_selected_acceptance_report",
    ):
        page = health_page_module.ProjectHealthPage(project_root=tmp_path)
        qtbot.addWidget(page)
        page._detail_text.setPlainText("旧验收报告预览")

        getattr(page, action_name)()

        detail_text = page._detail_text.toPlainText()
        assert detail_text == notifications[-1][0], action_name
        assert "旧验收报告预览" not in detail_text, action_name
        assert page._status_lbl.objectName() == "StatusWarningLabel", action_name


def test_project_health_page_acceptance_refresh_failure_does_not_break_initialization(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: (_ for _ in ()).throw(
            OSError("acceptance index unavailable")
        ),
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert page._acceptance_reports == []
    assert page._acceptance_center_combo.count() == 0
    assert "acceptance index unavailable" in page._detail_text.toPlainText()
    assert notifications[-1][1] == "ERROR"


def test_project_health_page_acceptance_refresh_failure_clears_stale_reports(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    report = SimpleNamespace(
        report_id="acceptance_1",
        generated_at="2026-04-21 12:00:00",
        markdown_path=str(tmp_path / "acceptance.md"),
        signature_status="待签字",
    )
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: [report],
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )
    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._detail_text.setPlainText("旧验收报告详情")
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: (_ for _ in ()).throw(
            OSError("acceptance index locked")
        ),
    )

    page._refresh_acceptance_reports()

    assert page._acceptance_reports == []
    assert page._acceptance_center_combo.count() == 0
    assert "acceptance index locked" in page._detail_text.toPlainText()
    assert "旧验收报告详情" not in page._detail_text.toPlainText()
    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert notifications[-1][1] == "ERROR"


def test_project_health_page_acceptance_refresh_recovers_after_failure(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "list_gui_localization_fix_candidates",
        lambda project_root=None: [],
    )
    report = SimpleNamespace(
        report_id="acceptance_1",
        generated_at="2026-04-21 12:00:00",
        markdown_path=str(tmp_path / "acceptance.md"),
        html_path="",
        pdf_path="",
        json_path="",
        summary="现场通过",
        signature_status="待签字",
        signed_by="",
        note="",
        archived=False,
    )
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: [],
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )
    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)

    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: (_ for _ in ()).throw(
            OSError("acceptance index locked")
        ),
    )
    assert page._refresh_acceptance_reports() is False
    assert "acceptance index locked" in page._detail_text.toPlainText()
    assert page._status_lbl.objectName() == "StatusErrorLabel"

    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: [report],
    )

    assert page._refresh_acceptance_reports() is True
    assert page._acceptance_reports == [report]
    assert page._acceptance_center_combo.count() == 1
    assert (
        page._detail_text.toPlainText()
        == "验收报告台账已刷新：1 份。请选择一份报告加载详情。"
    )
    assert page._status_lbl.objectName() == "MutedText"
    assert page._status_lbl.text() == "验收报告台账已刷新：1 份"


def test_project_health_page_acceptance_render_failure_restores_combo_signals(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: [],
    )
    monkeypatch.setattr(
        health_page_module,
        "list_gui_localization_fix_candidates",
        lambda project_root=None: [],
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )
    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)
    malformed_report = SimpleNamespace(
        report_id="acceptance_bad",
        generated_at="2026-04-21 12:00:00",
        markdown_path=str(tmp_path / "acceptance.md"),
    )
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: [malformed_report],
    )

    result = page._refresh_acceptance_reports()

    assert result is False
    assert page._acceptance_center_combo.signalsBlocked() is False
    assert page._acceptance_reports == []
    assert page._acceptance_center_combo.count() == 0
    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "验收报告台账渲染失败" in page._detail_text.toPlainText()
    assert notifications[-1][1] == "ERROR"


def test_project_health_page_acceptance_preview_failure_reports_error(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: [],
    )
    monkeypatch.setattr(
        health_page_module,
        "list_gui_localization_fix_candidates",
        lambda project_root=None: [],
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )
    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)
    report = SimpleNamespace(
        report_id="acceptance_1",
        generated_at="2026-04-21 12:00:00",
        markdown_path=str(tmp_path / "acceptance.md"),
        html_path="",
        pdf_path="",
        json_path="",
        summary="现场通过",
        signature_status="待签字",
        signed_by="",
        note="",
        archived=False,
    )
    page._acceptance_reports = [report]
    page._acceptance_center_combo.blockSignals(True)
    try:
        page._acceptance_center_combo.addItem("损坏验收报告", userData=report.report_id)
    finally:
        page._acceptance_center_combo.blockSignals(False)
    monkeypatch.setattr(
        health_page_module,
        "build_field_acceptance_report_preview",
        lambda record: (_ for _ in ()).throw(OSError("preview builder unavailable")),
    )
    page._detail_text.setPlainText("旧验收报告详情")

    result = page._load_selected_acceptance_report()

    assert result is False
    assert "旧验收报告详情" not in page._detail_text.toPlainText()
    assert "preview builder unavailable" in page._detail_text.toPlainText()
    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert notifications[-1][1] == "ERROR"


def test_project_health_page_acceptance_actions_stop_when_preview_fails(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "list_gui_localization_fix_candidates",
        lambda project_root=None: [],
    )
    report = SimpleNamespace(
        report_id="acceptance_1",
        generated_at="2026-04-21 12:00:00",
        markdown_path=str(tmp_path / "acceptance.md"),
        html_path="",
        pdf_path="",
        json_path="",
        summary="现场通过",
        signature_status="待签字",
        signed_by="",
        note="",
        archived=False,
    )
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: [report],
    )
    monkeypatch.setattr(
        health_page_module,
        "build_field_acceptance_report_preview",
        lambda record: "验收报告预览",
    )
    monkeypatch.setattr(
        health_page_module,
        "update_field_acceptance_report",
        lambda *args, **kwargs: report,
    )
    monkeypatch.setattr(
        health_page_module,
        "archive_field_acceptance_report",
        lambda *args, **kwargs: report,
    )

    for action_name in (
        "_save_acceptance_report_meta",
        "_archive_selected_acceptance_report",
    ):
        notifications = []
        monkeypatch.setattr(
            health_page_module.ToastNotification,
            "show_message",
            lambda message, level="INFO", _notifications=notifications: (
                _notifications.append((message, level))
            ),
        )
        page = health_page_module.ProjectHealthPage(project_root=tmp_path)
        qtbot.addWidget(page)
        monkeypatch.setattr(
            health_page_module,
            "build_field_acceptance_report_preview",
            lambda record, _action_name=action_name: (_ for _ in ()).throw(
                OSError(f"{_action_name} preview unavailable")
            ),
        )
        notifications.clear()

        getattr(page, action_name)()
        _wait_acceptance_lifecycle(qtbot, page)

        assert page._status_lbl.objectName() == "StatusErrorLabel", action_name
        assert (
            f"{action_name} preview unavailable" in page._detail_text.toPlainText()
        ), action_name
        assert notifications[-1][1] == "ERROR", action_name
        assert not any(level == "OK" for _, level in notifications), action_name
        monkeypatch.setattr(
            health_page_module,
            "build_field_acceptance_report_preview",
            lambda record: "验收报告预览",
        )


def test_project_health_page_acceptance_actions_stop_when_ledger_refresh_fails(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "list_gui_localization_fix_candidates",
        lambda project_root=None: [],
    )
    markdown_path = tmp_path / "acceptance.md"
    markdown_path.write_text("# 现场运行一页交付验收报告\n", encoding="utf-8")
    report = SimpleNamespace(
        report_id="acceptance_1",
        generated_at="2026-04-21 12:00:00",
        markdown_path=str(markdown_path),
        html_path="",
        pdf_path="",
        json_path="",
        summary="现场通过",
        signature_status="待签字",
        signed_by="",
        note="",
        archived=False,
    )
    monkeypatch.setattr(
        health_page_module,
        "export_field_acceptance_report",
        lambda project_root=None: report,
    )
    monkeypatch.setattr(
        health_page_module,
        "update_field_acceptance_report",
        lambda *args, **kwargs: report,
    )
    monkeypatch.setattr(
        health_page_module,
        "archive_field_acceptance_report",
        lambda *args, **kwargs: report,
    )

    for action_name in (
        "_export_field_acceptance_report",
        "_save_acceptance_report_meta",
        "_archive_selected_acceptance_report",
    ):
        refresh_calls = []

        def list_reports(
            project_root=None,
            _refresh_calls=refresh_calls,
            _action_name=action_name,
        ):
            _refresh_calls.append(True)
            if len(_refresh_calls) == 1:
                return [report]
            raise OSError(f"{_action_name} ledger unavailable")

        notifications = []
        monkeypatch.setattr(
            health_page_module, "list_field_acceptance_reports", list_reports
        )
        monkeypatch.setattr(
            health_page_module.ToastNotification,
            "show_message",
            lambda message, level="INFO", _notifications=notifications: (
                _notifications.append((message, level))
            ),
        )
        page = health_page_module.ProjectHealthPage(project_root=tmp_path)
        qtbot.addWidget(page)
        notifications.clear()

        getattr(page, action_name)()
        _wait_acceptance_lifecycle(qtbot, page)

        assert page._status_lbl.objectName() == "StatusErrorLabel", action_name
        assert f"{action_name} ledger unavailable" in page._detail_text.toPlainText(), (
            action_name
        )
        assert notifications[-1][1] == "ERROR", action_name
        assert not any(level == "OK" for _, level in notifications), action_name


def test_project_health_page_gui_fix_refresh_failure_does_not_break_initialization(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: [],
    )
    monkeypatch.setattr(
        health_page_module,
        "list_gui_localization_fix_candidates",
        lambda project_root=None: (_ for _ in ()).throw(
            OSError("gui fix index unavailable")
        ),
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert page._gui_fix_candidates == []
    assert page._gui_fix_combo.count() == 0
    assert page._gui_fix_table.rowCount() == 0
    assert "gui fix index unavailable" in page._detail_text.toPlainText()
    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert notifications[-1][1] == "ERROR"


def test_project_health_page_gui_fix_refresh_failure_clears_stale_candidates(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: [],
    )
    candidate = SimpleNamespace(
        candidate_id="fix_1",
        file_path="yolov8/gui/widgets/sample_page.py",
        line_no=12,
        source_text="Start Export",
        suggested_text="开始导出",
        english_terms=["Start", "Export"],
        confidence=0.95,
        selected=True,
        applied=False,
    )
    monkeypatch.setattr(
        health_page_module,
        "list_gui_localization_fix_candidates",
        lambda project_root=None: [candidate],
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )
    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._detail_text.setPlainText("旧中文化修复候选")
    monkeypatch.setattr(
        health_page_module,
        "list_gui_localization_fix_candidates",
        lambda project_root=None: (_ for _ in ()).throw(
            OSError("gui fix index locked")
        ),
    )

    page._refresh_gui_fix_candidates()

    assert page._gui_fix_candidates == []
    assert page._gui_fix_combo.count() == 0
    assert page._gui_fix_table.rowCount() == 0
    assert "gui fix index locked" in page._detail_text.toPlainText()
    assert "旧中文化修复候选" not in page._detail_text.toPlainText()
    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert notifications[-1][1] == "ERROR"


def test_project_health_page_gui_fix_refresh_recovers_after_failure(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: [],
    )
    monkeypatch.setattr(
        health_page_module,
        "list_gui_localization_fix_candidates",
        lambda project_root=None: [],
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )
    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)

    monkeypatch.setattr(
        health_page_module,
        "list_gui_localization_fix_candidates",
        lambda project_root=None: (_ for _ in ()).throw(
            OSError("gui fix index locked")
        ),
    )
    assert page._refresh_gui_fix_candidates() is False
    assert "gui fix index locked" in page._detail_text.toPlainText()
    assert page._status_lbl.objectName() == "StatusErrorLabel"

    monkeypatch.setattr(
        health_page_module,
        "list_gui_localization_fix_candidates",
        lambda project_root=None: [],
    )

    assert page._refresh_gui_fix_candidates() is True
    assert page._gui_fix_candidates == []
    assert page._gui_fix_combo.count() == 0
    assert page._gui_fix_table.rowCount() == 0
    assert (
        page._detail_text.toPlainText()
        == "暂无中文化修复候选，请先运行 GUI 中文化巡检或生成修复建议。"
    )
    assert page._status_lbl.objectName() == "StatusWarningLabel"
    assert page._status_lbl.text() == "GUI 中文化修复候选已刷新：0 项"


def test_project_health_page_gui_fix_malformed_confidence_remains_reviewable(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: [],
    )
    monkeypatch.setattr(
        health_page_module,
        "list_gui_localization_fix_candidates",
        lambda project_root=None: [],
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )
    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)
    malformed_candidate = SimpleNamespace(
        candidate_id="fix_bad",
        file_path="yolov8/gui/widgets/sample_page.py",
        line_no=12,
        source_text="Start Export",
        suggested_text="开始导出",
        confidence="invalid",
        selected=True,
        applied=False,
    )
    monkeypatch.setattr(
        health_page_module,
        "list_gui_localization_fix_candidates",
        lambda project_root=None: [malformed_candidate],
    )

    result = page._refresh_gui_fix_candidates()

    assert result is True
    assert page._gui_fix_combo.signalsBlocked() is False
    assert page._gui_fix_candidates == [malformed_candidate]
    assert page._gui_fix_combo.count() == 1
    assert "待确认 未知" in page._gui_fix_combo.currentText()
    assert page._gui_fix_table.rowCount() == 1
    assert page._gui_fix_table.item(0, 5).text() == "未知"
    assert page._status_lbl.objectName() != "StatusErrorLabel"
    assert not notifications


def test_project_health_page_acceptance_meta_save_failure_reports_error(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    report = SimpleNamespace(
        report_id="acceptance_1",
        generated_at="2026-04-21 12:00:00",
        markdown_path=str(tmp_path / "acceptance.md"),
        html_path="",
        pdf_path="",
        json_path="",
        summary="现场通过",
        signature_status="待签字",
        signed_by="",
        note="",
        archived=False,
    )
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: [report],
    )
    monkeypatch.setattr(
        health_page_module,
        "update_field_acceptance_report",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            OSError("metadata storage unavailable")
        ),
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)

    page._save_acceptance_report_meta()
    _wait_acceptance_lifecycle(qtbot, page)

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "metadata storage unavailable" in page._status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_project_health_page_acceptance_archive_failure_reports_error(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    report = SimpleNamespace(
        report_id="acceptance_1",
        generated_at="2026-04-21 12:00:00",
        markdown_path=str(tmp_path / "acceptance.md"),
        html_path="",
        pdf_path="",
        json_path="",
        summary="现场通过",
        signature_status="待签字",
        signed_by="",
        note="",
        archived=False,
    )
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: [report],
    )
    monkeypatch.setattr(
        health_page_module,
        "archive_field_acceptance_report",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            OSError("archive storage unavailable")
        ),
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)

    page._archive_selected_acceptance_report()
    _wait_acceptance_lifecycle(qtbot, page)

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "archive storage unavailable" in page._status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_project_health_page_acceptance_meta_save_recovers_after_failure(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "list_gui_localization_fix_candidates",
        lambda project_root=None: [],
    )
    report = SimpleNamespace(
        report_id="acceptance_1",
        generated_at="2026-04-21 12:00:00",
        markdown_path=str(tmp_path / "acceptance.md"),
        html_path="",
        pdf_path="",
        json_path="",
        summary="现场通过",
        signature_status="待签字",
        signed_by="",
        note="",
        archived=False,
    )
    updated_report = SimpleNamespace(
        **(
            report.__dict__
            | {
                "signature_status": "已签字",
                "signed_by": "现场负责人",
                "note": "复验通过",
            }
        )
    )
    reports = [report]
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: reports,
    )
    monkeypatch.setattr(
        health_page_module,
        "build_field_acceptance_report_preview",
        lambda record: (
            "验收报告预览\n"
            f"签字状态：{record.signature_status}\n"
            f"签字人：{record.signed_by or '-'}\n"
            f"备注：{record.note or '-'}\n"
            f"归档：{record.archived}"
        ),
    )
    update_calls = []

    def update_report(report_id, **kwargs):
        update_calls.append((report_id, kwargs))
        if len(update_calls) == 1:
            raise OSError("metadata storage locked")
        reports[:] = [updated_report]
        return updated_report

    monkeypatch.setattr(
        health_page_module, "update_field_acceptance_report", update_report
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._load_selected_acceptance_report()
    page._acceptance_signature_combo.setCurrentIndex(
        page._acceptance_signature_combo.findData("已签字")
    )
    page._acceptance_signer_edit.setText("现场负责人")
    page._acceptance_note_edit.setText("复验通过")

    page._save_acceptance_report_meta()
    _wait_acceptance_lifecycle(qtbot, page)

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "metadata storage locked" in page._status_lbl.text()
    assert "metadata storage locked" in page._detail_text.toPlainText()
    assert page._acceptance_signature_combo.currentData() == "已签字"
    assert page._acceptance_signer_edit.text() == "现场负责人"
    assert page._acceptance_note_edit.text() == "复验通过"
    assert notifications[-1][1] == "ERROR"

    page._save_acceptance_report_meta()
    _wait_acceptance_lifecycle(qtbot, page)

    detail_text = page._detail_text.toPlainText()
    assert "metadata storage locked" not in detail_text
    assert "签字状态：已签字" in detail_text
    assert "签字人：现场负责人" in detail_text
    assert "备注：复验通过" in detail_text
    assert page._status_lbl.objectName() == "MutedText"
    assert page._acceptance_signature_combo.currentData() == "已签字"
    assert page._acceptance_signer_edit.text() == "现场负责人"
    assert page._acceptance_note_edit.text() == "复验通过"
    assert notifications[-1] == ("验收报告签字与备注已保存", "OK")


def test_project_health_page_acceptance_archive_recovers_after_failure(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "list_gui_localization_fix_candidates",
        lambda project_root=None: [],
    )
    report = SimpleNamespace(
        report_id="acceptance_1",
        generated_at="2026-04-21 12:00:00",
        markdown_path=str(tmp_path / "acceptance.md"),
        html_path="",
        pdf_path="",
        json_path="",
        summary="现场通过",
        signature_status="已签字",
        signed_by="现场负责人",
        note="复验通过",
        archived=False,
    )
    archived_report = SimpleNamespace(**(report.__dict__ | {"archived": True}))
    reports = [report]
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: reports,
    )
    monkeypatch.setattr(
        health_page_module,
        "build_field_acceptance_report_preview",
        lambda record: (
            "验收报告预览\n"
            f"签字状态：{record.signature_status}\n"
            f"签字人：{record.signed_by or '-'}\n"
            f"备注：{record.note or '-'}\n"
            f"归档：{record.archived}"
        ),
    )
    archive_calls = []

    def archive_report(report_id, project_root=None):
        archive_calls.append(report_id)
        if len(archive_calls) == 1:
            raise OSError("archive storage locked")
        reports[:] = [archived_report]
        return archived_report

    monkeypatch.setattr(
        health_page_module, "archive_field_acceptance_report", archive_report
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._load_selected_acceptance_report()

    page._archive_selected_acceptance_report()
    _wait_acceptance_lifecycle(qtbot, page)

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "archive storage locked" in page._status_lbl.text()
    assert "archive storage locked" in page._detail_text.toPlainText()
    assert page._acceptance_signature_combo.currentData() == "已签字"
    assert page._acceptance_signer_edit.text() == "现场负责人"
    assert page._acceptance_note_edit.text() == "复验通过"
    assert notifications[-1][1] == "ERROR"

    page._archive_selected_acceptance_report()
    _wait_acceptance_lifecycle(qtbot, page)

    detail_text = page._detail_text.toPlainText()
    assert "archive storage locked" not in detail_text
    assert "归档：True" in detail_text
    assert "签字状态：已签字" in detail_text
    assert page._status_lbl.objectName() == "MutedText"
    assert page._acceptance_signature_combo.currentData() == "已签字"
    assert page._acceptance_signer_edit.text() == "现场负责人"
    assert page._acceptance_note_edit.text() == "复验通过"
    assert notifications[-1] == ("验收报告已归档", "OK")


def test_project_health_page_acceptance_center_and_gui_fix_assistant(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    acceptance_md = tmp_path / "acceptance.md"
    acceptance_pdf = tmp_path / "acceptance.pdf"
    acceptance_html = tmp_path / "acceptance.html"
    acceptance_json = tmp_path / "acceptance.json"
    acceptance_md.write_text("# 验收报告\n", encoding="utf-8")
    acceptance_pdf.write_text("pdf", encoding="utf-8")
    acceptance_html.write_text("<html></html>", encoding="utf-8")
    acceptance_json.write_text("{}", encoding="utf-8")
    report = SimpleNamespace(
        report_id="acceptance_1",
        generated_at="2026-04-21 12:00:00",
        markdown_path=str(acceptance_md),
        html_path=str(acceptance_html),
        pdf_path=str(acceptance_pdf),
        json_path=str(acceptance_json),
        summary="现场通过",
        signature_status="待签字",
        signed_by="",
        note="",
        archived=False,
    )
    candidate = SimpleNamespace(
        candidate_id="fix_1",
        file_path="yolov8/gui/widgets/sample_page.py",
        line_no=12,
        source_text="Start Export",
        suggested_text="开始导出",
        english_terms=["Start", "Export"],
        confidence=0.95,
        applied=False,
    )
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: [report],
    )
    monkeypatch.setattr(
        health_page_module,
        "build_field_acceptance_report_preview",
        lambda record: (
            f"验收报告中心\n签字状态：{record.signature_status}\n签字人：{record.signed_by or '-'}"
        ),
    )
    monkeypatch.setattr(
        health_page_module,
        "update_field_acceptance_report",
        lambda report_id, **kwargs: SimpleNamespace(
            **(
                report.__dict__
                | {
                    "signature_status": kwargs.get(
                        "signature_status", report.signature_status
                    ),
                    "signed_by": kwargs.get("signed_by", report.signed_by),
                    "note": kwargs.get("note", report.note),
                }
            )
        ),
    )
    monkeypatch.setattr(
        health_page_module,
        "archive_field_acceptance_report",
        lambda report_id, project_root=None: SimpleNamespace(
            **(report.__dict__ | {"archived": True})
        ),
    )
    monkeypatch.setattr(
        health_page_module,
        "list_gui_localization_fix_candidates",
        lambda project_root=None: [candidate],
    )
    monkeypatch.setattr(
        health_page_module,
        "build_gui_localization_fix_candidates",
        lambda project_root=None: [candidate],
    )
    monkeypatch.setattr(
        health_page_module,
        "apply_gui_localization_fix_candidates",
        lambda project_root=None, candidate_ids=None: [
            SimpleNamespace(**(candidate.__dict__ | {"applied": True}))
        ],
    )
    opened_dirs = []
    monkeypatch.setattr(
        health_page_module.QDesktopServices,
        "openUrl",
        lambda url: opened_dirs.append(url.toLocalFile()) or True,
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert page._acceptance_center_combo.count() == 1
    page._status_lbl.setObjectName("StatusErrorLabel")
    page._load_selected_acceptance_report()
    assert "验收报告中心" in page._detail_text.toPlainText()
    assert page._status_lbl.objectName() == "MutedText"

    page._acceptance_signature_combo.setCurrentIndex(
        page._acceptance_signature_combo.findData("已签字")
    )
    page._acceptance_signer_edit.setText("现场负责人")
    page._acceptance_note_edit.setText("现场验收通过")
    page._save_acceptance_report_meta()
    _wait_acceptance_lifecycle(qtbot, page)
    assert notifications[-1] == ("验收报告签字与备注已保存", "OK")

    page._export_selected_acceptance_pdf()
    assert Path(opened_dirs[-1]) == tmp_path

    page._archive_selected_acceptance_report()
    _wait_acceptance_lifecycle(qtbot, page)
    assert notifications[-1] == ("验收报告已归档", "OK")

    page._preview_selected_gui_fix()
    assert "开始导出" in page._detail_text.toPlainText()
    page._apply_selected_gui_fix()
    assert notifications[-1] == ("中文化修复已写回源码", "OK")


def test_project_health_page_acceptance_missing_pdf_reports_warning(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    report = SimpleNamespace(
        report_id="acceptance_1",
        generated_at="2026-04-21 12:00:00",
        markdown_path=str(tmp_path / "acceptance.md"),
        html_path="",
        pdf_path=str(tmp_path / "missing.pdf"),
        json_path="",
        summary="现场通过",
        signature_status="待签字",
        signed_by="",
        note="",
        archived=False,
    )
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: [report],
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._status_lbl.setObjectName("StatusErrorLabel")

    page._export_selected_acceptance_pdf()

    assert page._status_lbl.objectName() == "StatusWarningLabel"
    assert page._status_lbl.text() == "当前验收报告尚未生成 PDF"
    assert notifications[-1] == ("当前验收报告尚未生成 PDF", "WARN")


def test_project_health_page_acceptance_missing_pdf_warning_recovers_after_file_created(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    acceptance_pdf = tmp_path / "acceptance.pdf"
    report = SimpleNamespace(
        report_id="acceptance_1",
        generated_at="2026-04-21 12:00:00",
        markdown_path=str(tmp_path / "acceptance.md"),
        html_path="",
        pdf_path=str(acceptance_pdf),
        json_path="",
        summary="现场通过",
        signature_status="已签字",
        signed_by="现场负责人",
        note="复验通过",
        archived=False,
    )
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: [report],
    )
    monkeypatch.setattr(
        health_page_module,
        "list_gui_localization_fix_candidates",
        lambda project_root=None: [],
    )
    monkeypatch.setattr(
        health_page_module,
        "build_field_acceptance_report_preview",
        lambda record: (
            "验收报告预览\n"
            f"签字状态：{record.signature_status}\n"
            f"签字人：{record.signed_by or '-'}\n"
            f"备注：{record.note or '-'}"
        ),
    )
    opened_dirs = []
    monkeypatch.setattr(
        health_page_module.QDesktopServices,
        "openUrl",
        lambda url: opened_dirs.append(url.toLocalFile()) or True,
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._load_selected_acceptance_report()
    assert "验收报告预览" in page._detail_text.toPlainText()

    page._export_selected_acceptance_pdf()

    assert page._status_lbl.objectName() == "StatusWarningLabel"
    assert page._detail_text.toPlainText() == "当前验收报告尚未生成 PDF"
    assert notifications[-1] == ("当前验收报告尚未生成 PDF", "WARN")

    acceptance_pdf.write_text("pdf", encoding="utf-8")
    page._export_selected_acceptance_pdf()

    detail_text = page._detail_text.toPlainText()
    assert "当前验收报告尚未生成 PDF" not in detail_text
    assert "验收报告预览" in detail_text
    assert "签字状态：已签字" in detail_text
    assert page._status_lbl.objectName() == "MutedText"
    assert page._status_lbl.text() == f"验收报告 PDF 所在目录：{acceptance_pdf.parent}"
    assert [Path(path) for path in opened_dirs] == [acceptance_pdf.parent]
    assert notifications[-1] == ("已打开验收报告 PDF 所在目录", "OK")


def test_project_health_page_acceptance_pdf_open_failure_reports_error(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    acceptance_pdf = tmp_path / "acceptance.pdf"
    acceptance_pdf.write_text("pdf", encoding="utf-8")
    report = SimpleNamespace(
        report_id="acceptance_1",
        generated_at="2026-04-21 12:00:00",
        markdown_path=str(tmp_path / "acceptance.md"),
        html_path="",
        pdf_path=str(acceptance_pdf),
        json_path="",
        summary="现场通过",
        signature_status="待签字",
        signed_by="",
        note="",
        archived=False,
    )
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: [report],
    )
    monkeypatch.setattr(
        health_page_module.QDesktopServices, "openUrl", lambda url: False
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)

    page._export_selected_acceptance_pdf()

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "PDF" in page._status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_project_health_page_acceptance_pdf_open_recovers_after_failure(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    acceptance_pdf = tmp_path / "acceptance.pdf"
    acceptance_pdf.write_text("pdf", encoding="utf-8")
    report = SimpleNamespace(
        report_id="acceptance_1",
        generated_at="2026-04-21 12:00:00",
        markdown_path=str(tmp_path / "acceptance.md"),
        html_path="",
        pdf_path=str(acceptance_pdf),
        json_path="",
        summary="现场通过",
        signature_status="已签字",
        signed_by="现场负责人",
        note="复验通过",
        archived=False,
    )
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: [report],
    )
    monkeypatch.setattr(
        health_page_module,
        "list_gui_localization_fix_candidates",
        lambda project_root=None: [],
    )
    monkeypatch.setattr(
        health_page_module,
        "build_field_acceptance_report_preview",
        lambda record: (
            "验收报告预览\n"
            f"签字状态：{record.signature_status}\n"
            f"签字人：{record.signed_by or '-'}\n"
            f"备注：{record.note or '-'}"
        ),
    )
    open_results = iter((False, True))
    opened_dirs = []

    def open_url(url):
        opened_dirs.append(url.toLocalFile())
        return next(open_results)

    monkeypatch.setattr(health_page_module.QDesktopServices, "openUrl", open_url)
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._load_selected_acceptance_report()
    assert "验收报告预览" in page._detail_text.toPlainText()

    page._export_selected_acceptance_pdf()

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "无法打开验收报告 PDF 所在目录" in page._status_lbl.text()
    assert "无法打开验收报告 PDF 所在目录" in page._detail_text.toPlainText()
    assert "验收报告预览" not in page._detail_text.toPlainText()
    assert notifications[-1][1] == "ERROR"

    page._export_selected_acceptance_pdf()

    detail_text = page._detail_text.toPlainText()
    assert "无法打开验收报告 PDF 所在目录" not in detail_text
    assert "验收报告预览" in detail_text
    assert "签字状态：已签字" in detail_text
    assert page._status_lbl.objectName() == "MutedText"
    assert page._status_lbl.text() == f"验收报告 PDF 所在目录：{acceptance_pdf.parent}"
    assert page._acceptance_signature_combo.currentData() == "已签字"
    assert page._acceptance_signer_edit.text() == "现场负责人"
    assert page._acceptance_note_edit.text() == "复验通过"
    assert [Path(path) for path in opened_dirs] == [
        acceptance_pdf.parent,
        acceptance_pdf.parent,
    ]
    assert notifications[-1] == ("已打开验收报告 PDF 所在目录", "OK")


def test_project_health_page_apply_selected_gui_fix_failure_reports_error(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    candidate = SimpleNamespace(
        candidate_id="fix_1",
        file_path="yolov8/gui/widgets/sample_page.py",
        line_no=12,
        source_text="Start Export",
        suggested_text="开始导出",
        english_terms=["Start", "Export"],
        confidence=0.95,
        applied=False,
    )
    monkeypatch.setattr(
        health_page_module,
        "list_gui_localization_fix_candidates",
        lambda project_root=None: [candidate],
    )
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: [],
    )
    monkeypatch.setattr(
        health_page_module,
        "apply_gui_localization_fix_candidates",
        lambda **kwargs: (_ for _ in ()).throw(OSError("source locked")),
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)

    page._apply_selected_gui_fix()

    assert "source locked" in page._status_lbl.text()
    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert notifications[-1][1] == "ERROR"
    assert "source locked" in notifications[-1][0]


def test_project_health_page_repair_config_path_updates_config(
    qtbot, monkeypatch, tmp_path
):
    (tmp_path / "yolov8").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "pytest.ini").write_text(
        "[pytest]\nqt_api = pyside6\n", encoding="utf-8"
    )
    (tmp_path / "pyproject.toml").write_text(
        "[tool.black]\nline-length = 120\n", encoding="utf-8"
    )
    (tmp_path / "logs").mkdir()
    (tmp_path / "runs").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "config.yaml").write_text(
        """
gui:
  language: zh_CN
vision:
  depth:
    model_path: models/missing_midas.pt
""".strip(),
        encoding="utf-8",
    )
    selected_model = tmp_path / "yolov8" / "weights" / "midas_v31.pt"
    selected_model.parent.mkdir(parents=True)
    selected_model.write_text("stub", encoding="utf-8")

    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )
    monkeypatch.setattr(
        health_page_module.QFileDialog,
        "getOpenFileName",
        lambda *args, **kwargs: (str(selected_model), "模型文件 (*.pt)"),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert page._repair_combo.count() == 1
    assert "深度模型" in page._repair_combo.currentText()

    page._on_repair_config_path()

    config_text = (tmp_path / "config.yaml").read_text(encoding="utf-8")
    assert "model_path: yolov8/weights/midas_v31.pt" in config_text
    assert notifications[-1] == (
        "深度模型路径已更新: yolov8/weights/midas_v31.pt",
        "OK",
    )
    assert page._repair_combo.count() == 0


def test_project_health_page_repair_config_path_failure_reports_error(
    qtbot, monkeypatch, tmp_path
):
    (tmp_path / "yolov8").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "pytest.ini").write_text(
        "[pytest]\nqt_api = pyside6\n", encoding="utf-8"
    )
    (tmp_path / "pyproject.toml").write_text(
        "[tool.black]\nline-length = 120\n", encoding="utf-8"
    )
    (tmp_path / "logs").mkdir()
    (tmp_path / "runs").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "config.yaml").write_text(
        """
vision:
  depth:
    model_path: models/missing_midas.pt
""".strip(),
        encoding="utf-8",
    )
    selected_model = tmp_path / "yolov8" / "weights" / "midas_v31.pt"
    selected_model.parent.mkdir(parents=True)
    selected_model.write_text("stub", encoding="utf-8")
    monkeypatch.setattr(
        health_page_module.QFileDialog,
        "getOpenFileName",
        lambda *args, **kwargs: (str(selected_model), "模型文件 (*.pt)"),
    )
    monkeypatch.setattr(
        health_page_module,
        "repair_config_path",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("config locked")),
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._detail_text.setPlainText("旧修复详情")

    page._on_repair_config_path()

    assert "config locked" in page._status_lbl.text()
    assert "config locked" in page._detail_text.toPlainText()
    assert "旧修复详情" not in page._detail_text.toPlainText()
    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert notifications[-1][1] == "ERROR"


def test_project_health_page_ignore_config_path_failure_reports_error(
    qtbot, monkeypatch, tmp_path
):
    (tmp_path / "yolov8").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "pytest.ini").write_text(
        "[pytest]\nqt_api = pyside6\n", encoding="utf-8"
    )
    (tmp_path / "pyproject.toml").write_text(
        "[tool.black]\nline-length = 120\n", encoding="utf-8"
    )
    (tmp_path / "logs").mkdir()
    (tmp_path / "runs").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "config.yaml").write_text(
        """
vision:
  depth:
    model_path: models/missing_midas.pt
""".strip(),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        health_page_module,
        "ignore_config_path_issue",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("ignore locked")),
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._detail_text.setPlainText("旧修复详情")

    page._on_ignore_config_path()

    assert "ignore locked" in page._status_lbl.text()
    assert "ignore locked" in page._detail_text.toPlainText()
    assert "旧修复详情" not in page._detail_text.toPlainText()
    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert notifications[-1][1] == "ERROR"


def test_project_health_page_repair_actions_without_issue_report_warning(
    qtbot, monkeypatch
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "find_missing_config_paths",
        lambda project_root=None: [],
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )
    page = health_page_module.ProjectHealthPage()
    qtbot.addWidget(page)

    for action_name in (
        "_on_repair_config_path",
        "_on_copy_config_path",
        "_on_create_config_path_dir",
        "_on_open_config_path_dir",
        "_on_ignore_config_path",
        "_on_install_depth_model",
    ):
        page._status_lbl.setObjectName("StatusErrorLabel")
        page._detail_text.setPlainText("旧修复详情")
        getattr(page, action_name)()

        assert page._status_lbl.objectName() == "StatusWarningLabel", action_name
        assert page._status_lbl.text() == notifications[-1][0], action_name
        assert page._detail_text.toPlainText() == notifications[-1][0], action_name
        assert "旧修复详情" not in page._detail_text.toPlainText(), action_name


def test_project_health_page_repair_panel_restores_combo_signals_on_render_failure(
    qtbot, monkeypatch
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "find_missing_config_paths",
        lambda project_root=None: [],
    )
    page = health_page_module.ProjectHealthPage()
    qtbot.addWidget(page)

    class _FailingCombo:
        def __init__(self):
            self.signals_blocked = False

        def blockSignals(self, blocked):
            previous = self.signals_blocked
            self.signals_blocked = blocked
            return previous

        def clear(self):
            pass

        def addItem(self, text, data):
            raise RuntimeError("repair combo render failed")

    combo = _FailingCombo()
    page._repair_combo = combo
    page._missing_config_paths = [
        SimpleNamespace(
            label="深度模型",
            raw_path="models/missing.pt",
            dotted_key="vision.depth.model_path",
        )
    ]

    try:
        page._refresh_repair_panel()
    except RuntimeError:
        pass

    assert combo.signals_blocked is False


def test_project_health_page_installs_depth_model_from_repair_panel(
    qtbot, monkeypatch, tmp_path
):
    (tmp_path / "yolov8").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "pytest.ini").write_text(
        "[pytest]\nqt_api = pyside6\n", encoding="utf-8"
    )
    (tmp_path / "pyproject.toml").write_text(
        "[tool.black]\nline-length = 120\n", encoding="utf-8"
    )
    (tmp_path / "logs").mkdir()
    (tmp_path / "runs").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "config.yaml").write_text(
        """
vision:
  depth:
    model_path: models/missing_midas.pt
""".strip(),
        encoding="utf-8",
    )
    notifications = []
    install_calls = []

    def fake_install_depth_model(project_root=None, target_path=None):
        install_calls.append((project_root, Path(target_path)))
        installed_model = tmp_path / "yolov8" / "weights" / "midas_v21_small_256.pt"
        installed_model.parent.mkdir(parents=True)
        installed_model.write_text("stub", encoding="utf-8")
        stored_path = health_checks_module.repair_config_path(
            "vision.depth.model_path",
            installed_model,
            tmp_path,
        )
        return DepthModelInstallResult(
            success=True,
            message=f"深度模型已安装并写回配置：{stored_path}",
            target_path=installed_model,
            source_path=installed_model,
            stored_path=stored_path,
        )

    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )
    monkeypatch.setattr(
        health_page_module, "install_depth_model", fake_install_depth_model
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert page._repair_install_depth_btn.text() == "安装 MiDaS（可选）"
    assert page._repair_install_depth_btn.isEnabled() is True
    assert "不影响目标检测、训练和评估" in page._repair_hint.text()

    page._on_install_depth_model()
    qtbot.waitUntil(
        lambda: (
            page._depth_install_thread is None
            and page._health_refresh_thread is None
            and bool(notifications)
            and page._repair_combo.count() == 0
        ),
        timeout=10000,
    )

    assert install_calls == [(tmp_path, tmp_path / "models" / "missing_midas.pt")]
    assert notifications[-1] == (
        "深度模型已安装并写回配置：yolov8/weights/midas_v21_small_256.pt",
        "OK",
    )
    assert "model_path: yolov8/weights/midas_v21_small_256.pt" in (
        tmp_path / "config.yaml"
    ).read_text(encoding="utf-8")
    assert page._repair_combo.count() == 0


def test_project_health_page_depth_model_install_failures_report_error(
    qtbot, monkeypatch
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "find_missing_config_paths",
        lambda project_root=None: [],
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )
    page = health_page_module.ProjectHealthPage()
    qtbot.addWidget(page)

    page._on_depth_model_installed(
        SimpleNamespace(success=False, message="模型校验失败")
    )

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert page._status_lbl.text() == "模型校验失败"
    assert page._detail_text.toPlainText() == "模型校验失败"
    assert notifications[-1] == ("模型校验失败", "ERROR")

    page._status_lbl.setObjectName("MutedText")
    page._on_depth_model_install_failed("下载连接中断")

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert page._status_lbl.text() == "深度模型安装失败: 下载连接中断"
    assert page._detail_text.toPlainText() == "深度模型安装失败: 下载连接中断"
    assert notifications[-1] == ("深度模型安装失败: 下载连接中断", "ERROR")


@pytest.mark.parametrize("failure_stage", ("construct", "start"))
def test_project_health_page_depth_model_thread_start_failure_rolls_back(
    qtbot,
    monkeypatch,
    failure_stage,
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "find_missing_config_paths",
        lambda project_root=None: [],
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    class _Signal:
        def connect(self, slot):
            self.slot = slot

    class _FailingDepthThread:
        def __init__(self, project_root, target_path, parent):
            if failure_stage == "construct":
                raise RuntimeError("depth thread construct failed")
            self.install_done = _Signal()
            self.install_failed = _Signal()
            self.finished = _Signal()

        def start(self):
            raise RuntimeError("depth thread start failed")

    monkeypatch.setattr(
        health_page_module, "_DepthModelInstallThread", _FailingDepthThread
    )
    page = health_page_module.ProjectHealthPage()
    qtbot.addWidget(page)
    page._missing_config_paths = [
        SimpleNamespace(
            label="深度模型",
            raw_path="models/missing.pt",
            resolved_path=Path("models/missing.pt").resolve(),
            dotted_key="vision.depth.model_path",
        )
    ]
    page._refresh_repair_panel()

    page._on_install_depth_model()

    assert page._depth_install_thread is None
    assert page._repair_install_depth_btn.isEnabled() is True
    assert page._repair_install_depth_btn.text() == "安装 MiDaS（可选）"
    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert f"depth thread {failure_stage} failed" in page._status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_project_health_page_repair_helpers_copy_create_and_open(
    qtbot, monkeypatch, tmp_path
):
    (tmp_path / "yolov8").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "pytest.ini").write_text(
        "[pytest]\nqt_api = pyside6\n", encoding="utf-8"
    )
    (tmp_path / "pyproject.toml").write_text(
        "[tool.black]\nline-length = 120\n", encoding="utf-8"
    )
    (tmp_path / "logs").mkdir()
    (tmp_path / "runs").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "config.yaml").write_text(
        """
vision:
  depth:
    model_path: models/depth/missing_midas.pt
""".strip(),
        encoding="utf-8",
    )
    notifications = []
    opened_dirs = []

    class _FakeClipboard:
        def __init__(self):
            self._text = ""

        def setText(self, text):
            self._text = text

        def text(self):
            return self._text

    fake_clipboard = _FakeClipboard()
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )
    monkeypatch.setattr(
        health_page_module.QApplication,
        "clipboard",
        staticmethod(lambda: fake_clipboard),
    )
    monkeypatch.setattr(
        health_page_module.QDesktopServices,
        "openUrl",
        lambda url: opened_dirs.append(url.toLocalFile()) or True,
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)

    expected_missing_path = str(tmp_path / "models" / "depth" / "missing_midas.pt")
    page._status_lbl.setObjectName("StatusErrorLabel")
    page._on_copy_config_path()
    assert fake_clipboard.text() == expected_missing_path
    assert page._status_lbl.objectName() == "MutedText"
    assert page._status_lbl.text() == "已复制缺失路径: 深度模型"
    assert page._detail_text.toPlainText() == "已复制缺失路径: 深度模型"
    assert notifications[-1] == ("已复制缺失路径: 深度模型", "OK")

    page._status_lbl.setObjectName("StatusErrorLabel")
    page._detail_text.setPlainText("旧修复详情")
    page._on_open_config_path_dir()
    assert page._status_lbl.objectName() == "StatusWarningLabel"
    assert page._status_lbl.text() == "目标目录不存在，请先创建目标目录"
    assert page._detail_text.toPlainText() == "目标目录不存在，请先创建目标目录"
    assert "旧修复详情" not in page._detail_text.toPlainText()
    assert notifications[-1] == ("目标目录不存在，请先创建目标目录", "WARN")
    assert opened_dirs == []

    page._status_lbl.setObjectName("StatusErrorLabel")
    page._on_create_config_path_dir()
    assert (tmp_path / "models" / "depth").is_dir()
    assert page._status_lbl.objectName() == "MutedText"
    assert page._status_lbl.text().startswith("目标目录已创建: ")
    assert page._detail_text.toPlainText().startswith("目标目录已创建: ")
    assert notifications[-1][1] == "OK"

    page._status_lbl.setObjectName("StatusErrorLabel")
    page._on_open_config_path_dir()
    assert [Path(path) for path in opened_dirs] == [tmp_path / "models" / "depth"]
    assert page._status_lbl.objectName() == "MutedText"
    assert page._status_lbl.text().startswith("已打开目录: ")
    assert page._detail_text.toPlainText().startswith("已打开目录: ")
    assert notifications[-1][1] == "OK"


def test_project_health_page_repair_helper_failures_report_error(
    qtbot, monkeypatch, tmp_path
):
    (tmp_path / "yolov8").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "pytest.ini").write_text(
        "[pytest]\nqt_api = pyside6\n", encoding="utf-8"
    )
    (tmp_path / "pyproject.toml").write_text(
        "[tool.black]\nline-length = 120\n", encoding="utf-8"
    )
    (tmp_path / "logs").mkdir()
    (tmp_path / "runs").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "config.yaml").write_text(
        """
vision:
  depth:
    model_path: models/depth/missing_midas.pt
""".strip(),
        encoding="utf-8",
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )
    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)
    target_directory = tmp_path / "models" / "depth"
    original_mkdir = Path.mkdir

    def failing_mkdir(path, *args, **kwargs):
        if path == target_directory:
            raise OSError("directory locked")
        return original_mkdir(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", failing_mkdir)
    page._on_create_config_path_dir()

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "directory locked" in page._status_lbl.text()
    assert "directory locked" in page._detail_text.toPlainText()
    assert notifications[-1][1] == "ERROR"

    monkeypatch.setattr(Path, "mkdir", original_mkdir)
    target_directory.mkdir(parents=True)
    monkeypatch.setattr(
        health_page_module.QDesktopServices, "openUrl", lambda url: False
    )
    page._status_lbl.setObjectName("MutedText")
    page._on_open_config_path_dir()

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert page._status_lbl.text().startswith("无法打开目录: ")
    assert page._detail_text.toPlainText().startswith("无法打开目录: ")
    assert notifications[-1][1] == "ERROR"


def test_project_health_page_registered_in_navigation_and_layout(qtbot):
    nav = NavBar()
    qtbot.addWidget(nav)

    assert "project_health" in nav._buttons
    assert nav._buttons["project_health"].toolTip() == "项目健康"

    container = health_page_module.QWidget()
    qtbot.addWidget(container)
    manager = LayoutManager(container)

    assert "project_health" in manager._lazy_registry
    page = manager.project_health_page
    assert page is not None
    assert page.__class__.__name__ == "ProjectHealthPage"


def test_project_health_page_archives_historical_training_models(
    qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    notifications = []
    updates = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    def fake_archive(project_root=None):
        assert project_root == tmp_path
        return HistoricalTrainingArchiveResult(
            discovered_runs=2,
            archived_runs=2,
            archived_rel_paths=[
                "yolov8/weights/shape4_best.pt",
                "yolov8/weights/shape2_best.pt",
            ],
            primary_rel_paths=[
                "yolov8/weights/shape4_best.pt",
                "yolov8/weights/shape2_best.pt",
            ],
        )

    monkeypatch.setattr(
        health_page_module, "archive_historical_training_models", fake_archive
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page.model_assets_updated.connect(updates.append)
    page._detail_text.setPlainText("旧归档详情")

    page._on_archive_training_models()
    qtbot.waitUntil(
        lambda: page._archive_models_thread is None and bool(notifications),
        timeout=5000,
    )

    assert "已归档 2 个模型文件" in page._status_lbl.text()
    assert "已归档 2 个模型文件" in page._detail_text.toPlainText()
    assert "旧归档详情" not in page._detail_text.toPlainText()
    assert notifications[-1] == ("历史模型归档完成：2 个文件已进入统一模型目录。", "OK")
    assert updates == [
        [
            "yolov8/weights/shape4_best.pt",
            "yolov8/weights/shape2_best.pt",
        ]
    ]
    assert page._archive_models_btn.text() == "归档历史模型"


def test_project_health_page_archive_failure_uses_error_status(qtbot, monkeypatch):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage()
    qtbot.addWidget(page)
    page._detail_text.setPlainText("旧归档详情")

    page._on_archive_training_models_failed("archive locked")

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "archive locked" in page._status_lbl.text()
    assert "archive locked" in page._detail_text.toPlainText()
    assert "旧归档详情" not in page._detail_text.toPlainText()
    assert notifications[-1][1] == "ERROR"


def test_project_health_page_archive_running_reports_warning(qtbot, monkeypatch):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )
    page = health_page_module.ProjectHealthPage()
    qtbot.addWidget(page)
    page._archive_models_thread = SimpleNamespace(isRunning=lambda: True)
    page._status_lbl.setObjectName("StatusErrorLabel")
    page._detail_text.setPlainText("旧归档详情")

    page._on_archive_training_models()

    assert page._status_lbl.objectName() == "StatusWarningLabel"
    assert page._status_lbl.text() == "历史模型归档任务正在进行中，请稍候。"
    assert page._detail_text.toPlainText() == "历史模型归档任务正在进行中，请稍候。"
    assert "旧归档详情" not in page._detail_text.toPlainText()
    assert notifications[-1] == ("历史模型归档任务正在进行中，请稍候。", "INFO")


def test_project_health_page_archive_start_resets_status_style(qtbot, monkeypatch):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    created_threads = []

    class _Signal:
        def connect(self, slot):
            self.slot = slot

    class _FakeArchiveThread:
        def __init__(self, project_root, parent):
            self.archive_done = _Signal()
            self.archive_failed = _Signal()
            self.finished = _Signal()
            self.started = False
            created_threads.append(self)

        def start(self):
            self.started = True

    monkeypatch.setattr(
        health_page_module, "_ArchiveTrainingModelsThread", _FakeArchiveThread
    )
    page = health_page_module.ProjectHealthPage()
    qtbot.addWidget(page)
    page._status_lbl.setObjectName("StatusErrorLabel")
    page._detail_text.setPlainText("旧归档详情")

    page._on_archive_training_models()

    assert page._status_lbl.objectName() == "MutedText"
    assert page._status_lbl.text() == "正在归档 runs 目录中的历史训练模型..."
    assert page._detail_text.toPlainText() == "正在归档 runs 目录中的历史训练模型..."
    assert "旧归档详情" not in page._detail_text.toPlainText()
    assert created_threads[0].started is True


@pytest.mark.parametrize("failure_stage", ("construct", "start"))
def test_project_health_page_archive_thread_start_failure_rolls_back(
    qtbot,
    monkeypatch,
    failure_stage,
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    class _Signal:
        def connect(self, slot):
            self.slot = slot

    class _FailingArchiveThread:
        def __init__(self, project_root, parent):
            if failure_stage == "construct":
                raise RuntimeError("archive thread construct failed")
            self.archive_done = _Signal()
            self.archive_failed = _Signal()
            self.finished = _Signal()

        def start(self):
            raise RuntimeError("archive thread start failed")

    monkeypatch.setattr(
        health_page_module, "_ArchiveTrainingModelsThread", _FailingArchiveThread
    )
    page = health_page_module.ProjectHealthPage()
    qtbot.addWidget(page)

    page._on_archive_training_models()

    assert page._archive_models_thread is None
    assert page._archive_models_btn.isEnabled() is True
    assert page._archive_models_btn.text() == "归档历史模型"
    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert f"archive thread {failure_stage} failed" in page._status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_project_health_page_archive_empty_result_reports_warning(qtbot, monkeypatch):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )
    page = health_page_module.ProjectHealthPage()
    qtbot.addWidget(page)
    page._detail_text.setPlainText("旧归档详情")

    page._on_archive_training_models_done(
        SimpleNamespace(
            archived_rel_paths=[],
            discovered_runs=0,
            archived_runs=0,
        )
    )

    assert page._status_lbl.objectName() == "StatusWarningLabel"
    assert page._status_lbl.text() == "未发现可归档的历史训练模型。"
    assert page._detail_text.toPlainText() == "未发现可归档的历史训练模型。"
    assert "旧归档详情" not in page._detail_text.toPlainText()
    assert notifications[-1] == ("未发现 runs 目录中的历史训练模型。", "INFO")
