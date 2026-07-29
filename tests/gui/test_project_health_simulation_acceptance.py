from dataclasses import replace
from pathlib import Path

from yolov8.gui.widgets import project_health_page as health_page_module
from yolov8.gui.widgets import project_health_page_helpers as health_helpers_module
from yolov8.gui.widgets.project_health_page_simulation_worker import (
    _SimulationAcceptanceThread,
)
from yolov8.gui.widgets import (
    project_health_page_simulation_presenter as simulation_presenter,
)
from yolov8.simulation.acceptance import (
    AcceptanceExecutionResult,
    AcceptanceExecutionSettings,
    AcceptanceRunResult,
    JUnitSummary,
    SuitePreflight,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _health_results():
    return [health_helpers_module.HealthCheckResult("Python 环境", "ok", "解释器可用")]


def _make_page(qtbot, monkeypatch):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _health_results(),
    )
    monkeypatch.setattr(
        health_page_module, "find_missing_config_paths", lambda project_root=None: []
    )
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: [],
    )
    page = health_page_module.ProjectHealthPage(project_root=PROJECT_ROOT)
    qtbot.addWidget(page)
    return page


def test_simulation_acceptance_tab_renders_all_suites_and_retained_targets(
    qtbot, monkeypatch
):
    page = _make_page(qtbot, monkeypatch)

    assert page._diagnostic_tabs.tabText(2) == "无硬件验收"
    assert page._simulation_table.rowCount() == 13
    assert page._simulation_gap_table.rowCount() == 2
    assert page._simulation_suite_combo.count() == 13
    assert page._simulation_table.item(0, 0).text() == "export_deploy"
    assert page._simulation_table.item(0, 3).text() == "16"
    assert page._simulation_suite_combo.findData("ppyoloe_end_to_end") >= 0
    assert page._simulation_run_all_btn.icon().isNull() is False
    assert page._simulation_cancel_btn.isEnabled() is False


def test_installed_runtime_shows_source_workspace_boundary_as_warning(
    qtbot, monkeypatch, tmp_path
):
    missing_profile = tmp_path / "config" / "simulation_acceptance.yaml"
    monkeypatch.setattr(
        simulation_presenter,
        "_simulation_profile_location",
        lambda _page: simulation_presenter.resolve_simulation_profile_location(
            missing_profile.relative_to(tmp_path),
            current_directory=tmp_path,
            package_project_root=tmp_path / "site-packages",
        ),
    )
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _health_results(),
    )
    monkeypatch.setattr(
        health_page_module, "find_missing_config_paths", lambda project_root=None: []
    )
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: [],
    )

    page = health_page_module.ProjectHealthPage()
    qtbot.addWidget(page)

    assert page._simulation_profile is None
    assert page._simulation_profile_source_required is True
    assert "仅在项目源码工作区中可运行" in page._simulation_summary_lbl.text()
    assert page._simulation_summary_lbl.objectName() == "StatusWarningLabel"
    assert page._simulation_preflight_btn.isEnabled() is False
    assert page._simulation_run_all_btn.isEnabled() is False
    assert page._simulation_table.isHidden() is True
    assert page._simulation_gap_table.isHidden() is True
    assert page._simulation_panel.maximumHeight() == 110


def test_explicit_non_source_root_skips_missing_profile_loader(
    qtbot,
    monkeypatch,
    tmp_path,
    caplog,
):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _health_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "find_missing_config_paths",
        lambda project_root=None: [],
    )
    monkeypatch.setattr(
        health_page_module,
        "list_field_acceptance_reports",
        lambda project_root=None: [],
    )
    monkeypatch.setattr(
        health_page_module,
        "load_simulation_acceptance_profile",
        lambda _path: (_ for _ in ()).throw(
            AssertionError("missing non-source profile must not be loaded")
        ),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert page._simulation_profile is None
    assert page._simulation_profile_source_required is True
    assert page._simulation_summary_lbl.objectName() == "StatusWarningLabel"
    assert not any(
        "无硬件验收配置加载失败" in record.getMessage() for record in caplog.records
    )


def test_simulation_preflight_updates_each_suite_state(qtbot, monkeypatch):
    page = _make_page(qtbot, monkeypatch)
    results = tuple(
        SuitePreflight(
            suite_id=suite.suite_id,
            available=suite.suite_id != "plugin_tts",
            issues=()
            if suite.suite_id != "plugin_tts"
            else ("missing module: pyttsx3",),
        )
        for suite in page._simulation_profile.suites
    )

    page._on_simulation_preflight_done(results)

    assert page._simulation_suite_states["export_deploy"]["preflight"] == "就绪"
    assert page._simulation_suite_states["plugin_tts"]["preflight"] == "阻塞"
    assert "12/13 套就绪" in page._simulation_summary_lbl.text()
    assert "missing module: pyttsx3" in page._simulation_output_text.toPlainText()


def test_selected_suite_run_is_non_blocking_and_cancellable(qtbot, monkeypatch):
    page = _make_page(qtbot, monkeypatch)
    created = []

    class Hook:
        def connect(self, slot):
            self.slot = slot

    class Thread:
        def __init__(self, runner, settings, *, preflight_only, suite_ids, parent):
            self.runner = runner
            self.settings = settings
            self.preflight_only = preflight_only
            self.suite_ids = suite_ids
            self.parent = parent
            self.preflight_done = Hook()
            self.execution_done = Hook()
            self.execution_failed = Hook()
            self.finished = Hook()
            self.running = False
            self.stop_requested = False
            created.append(self)

        def start(self):
            self.running = True

        def isRunning(self):
            return self.running

        def request_stop(self):
            self.stop_requested = True

    monkeypatch.setattr(health_page_module, "_SimulationAcceptanceThread", Thread)
    index = page._simulation_suite_combo.findData("plugin_mediapipe")
    page._simulation_suite_combo.setCurrentIndex(index)

    page._run_selected_simulation_suite()

    assert created[0].suite_ids == ("plugin_mediapipe",)
    assert created[0].preflight_only is False
    assert created[0].running is True
    assert page._simulation_suite_states["plugin_mediapipe"]["run"] == "运行中"
    assert page._simulation_cancel_btn.isEnabled() is True
    assert page._simulation_suite_combo.isEnabled() is False

    page._cancel_simulation_acceptance()

    assert created[0].stop_requested is True
    assert page._simulation_cancel_btn.isEnabled() is False
    created[0].running = False
    page._on_simulation_thread_finished()


def test_simulation_execution_result_updates_junit_summary_and_output(
    qtbot, monkeypatch, tmp_path
):
    page = _make_page(qtbot, monkeypatch)
    preflight = tuple(
        SuitePreflight(suite.suite_id, True, ())
        for suite in page._simulation_profile.suites
    )
    junit = JUnitSummary(
        tests=30, failures=0, errors=0, skipped=0, duration_seconds=12.5
    )
    report_path = tmp_path / "junit.xml"
    acceptance = AcceptanceRunResult(
        returncode=0,
        command=("python", "-m", "pytest"),
        junit_path=report_path,
        junit=junit,
        preflight=preflight,
        successful=True,
    )
    page._simulation_active_suite_ids = tuple(
        suite.suite_id for suite in page._simulation_profile.suites
    )

    page._on_simulation_execution_done(
        AcceptanceExecutionResult(
            acceptance=acceptance,
            cancelled=False,
            timed_out=False,
            output="30 passed",
        )
    )

    assert all(
        state["run"] == "通过" for state in page._simulation_suite_states.values()
    )
    assert "30 个用例" in page._simulation_summary_lbl.text()
    assert "耗时 12.5 秒" in page._simulation_summary_lbl.text()
    assert "30 passed" in page._simulation_output_text.toPlainText()
    assert str(report_path) in page._simulation_output_text.toPlainText()


def test_simulation_report_directory_uses_selected_or_aggregate_junit(
    qtbot, monkeypatch, tmp_path
):
    page = _make_page(qtbot, monkeypatch)
    pytest_settings = replace(page._simulation_profile.pytest, junit_xml="junit.xml")
    page._simulation_profile = replace(
        page._simulation_profile,
        working_directory=tmp_path,
        pytest=pytest_settings,
    )
    report_path = tmp_path / "junit.xml"
    report_path.write_text("<testsuite tests='0'/>", encoding="utf-8")
    opened = []
    monkeypatch.setattr(
        health_page_module.QDesktopServices,
        "openUrl",
        lambda url: opened.append(url.toLocalFile()) or True,
    )

    page._open_simulation_report_directory()

    assert [Path(item) for item in opened] == [tmp_path]
    assert "已打开验收报告目录" in page._simulation_summary_lbl.text()


def test_project_health_shutdown_requests_simulation_process_cleanup(
    qtbot, monkeypatch
):
    page = _make_page(qtbot, monkeypatch)

    class Thread:
        def __init__(self):
            self.stop_requested = False
            self.interrupted = False
            self.quit_requested = False

        def isRunning(self):
            return True

        def request_stop(self):
            self.stop_requested = True

        def requestInterruption(self):
            self.interrupted = True

        def quit(self):
            self.quit_requested = True

        def wait(self, timeout):
            return True

    thread = Thread()
    page._simulation_thread = thread

    assert page.shutdown_background_tasks(timeout_ms=100) is True
    assert thread.stop_requested is True
    assert thread.interrupted is True
    assert thread.quit_requested is True
    assert page._simulation_thread is None


def test_simulation_worker_emits_preflight_result_off_main_thread(qtbot):
    expected = (SuitePreflight("smoke", True, ()),)

    class Runner:
        def preflight(self, suite_ids):
            assert suite_ids == ("smoke",)
            return expected

    worker = _SimulationAcceptanceThread(
        Runner(),
        AcceptanceExecutionSettings(
            poll_interval_seconds=0.01,
            terminate_timeout_seconds=0.1,
            output_max_chars=100,
        ),
        preflight_only=True,
        suite_ids=("smoke",),
    )

    with qtbot.waitSignal(worker.preflight_done, timeout=2000) as signal:
        worker.start()

    assert signal.args == [expected]
    assert worker.wait(1000) is True
