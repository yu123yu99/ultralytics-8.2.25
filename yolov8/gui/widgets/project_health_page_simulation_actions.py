"""Hardware-free acceptance actions for ProjectHealthPage."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

from PySide6.QtCore import QUrl

from yolov8.gui.widgets.project_health_page_simulation_presenter import (
    _project_health_facade,
    _set_simulation_message,
    _simulation_execution_settings,
)
from yolov8.gui.widgets.project_health_page_simulation_worker import _SimulationAcceptanceThread
from yolov8.simulation.acceptance import (
    AcceptanceExecutionResult,
    SimulationAcceptanceRunner,
)


logger = logging.getLogger(__name__)
def _simulation_thread_running(self) -> bool:
    thread = self._simulation_thread
    if thread is None:
        return False
    try:
        return bool(thread.isRunning())
    except RuntimeError:
        return False


def _start_simulation_task(
    self,
    *,
    preflight_only: bool,
    suite_ids: Sequence[str] | None = None,
) -> None:
    profile = self._simulation_profile
    if profile is None:
        _set_simulation_message(self, "无硬件验收配置不可用。", object_name="StatusErrorLabel", toast_level="ERROR")
        return
    if _simulation_thread_running(self):
        _set_simulation_message(self, "无硬件验收任务正在运行。", object_name="StatusWarningLabel", toast_level="INFO")
        return

    selected = tuple(suite.suite_id for suite in profile.select_suites(suite_ids))
    self._simulation_active_suite_ids = selected
    self._simulation_active_preflight = preflight_only
    state_key = "preflight" if preflight_only else "run"
    state_text = "预检中" if preflight_only else "运行中"
    for suite_id in selected:
        self._simulation_suite_states[suite_id][state_key] = state_text
    self._refresh_simulation_acceptance_panel()
    self._set_simulation_running_state(True, preflight_only=preflight_only)
    _set_simulation_message(self, "正在执行环境预检..." if preflight_only else "正在执行无硬件验收...")

    try:
        runner = SimulationAcceptanceRunner(profile)
        worker_class = getattr(_project_health_facade(), "_SimulationAcceptanceThread", _SimulationAcceptanceThread)
        self._simulation_thread = worker_class(
            runner,
            _simulation_execution_settings(),
            preflight_only=preflight_only,
            suite_ids=suite_ids,
            parent=self,
        )
        self._simulation_thread.preflight_done.connect(self._on_simulation_preflight_done)
        self._simulation_thread.execution_done.connect(self._on_simulation_execution_done)
        self._simulation_thread.execution_failed.connect(self._on_simulation_execution_failed)
        self._simulation_thread.finished.connect(self._on_simulation_thread_finished)
        self._simulation_thread.start()
    except Exception as exc:
        logger.exception("无硬件验收任务启动失败")
        self._simulation_thread = None
        self._set_simulation_running_state(False)
        self._on_simulation_execution_failed(f"任务启动失败：{exc}")


def _run_simulation_preflight(self) -> None:
    _start_simulation_task(self, preflight_only=True)


def _run_all_simulation_suites(self) -> None:
    _start_simulation_task(self, preflight_only=False)


def _run_selected_simulation_suite(self) -> None:
    suite_id = self._simulation_suite_combo.currentData()
    if not suite_id:
        _set_simulation_message(self, "当前没有可运行的验收套件。", object_name="StatusWarningLabel")
        return
    _start_simulation_task(self, preflight_only=False, suite_ids=(str(suite_id),))


def _cancel_simulation_acceptance(self) -> None:
    if not _simulation_thread_running(self):
        return
    request_stop = getattr(self._simulation_thread, "request_stop", None)
    if callable(request_stop):
        request_stop()
    else:
        self._simulation_thread.requestInterruption()
    self._simulation_cancel_btn.setEnabled(False)
    _set_simulation_message(self, "正在取消无硬件验收并清理子进程...")


def _on_simulation_preflight_done(self, results) -> None:
    results = tuple(results)
    blocked = 0
    details: list[str] = []
    for result in results:
        self._simulation_suite_states[result.suite_id]["preflight"] = "就绪" if result.available else "阻塞"
        if not result.available:
            blocked += 1
            details.append(f"{result.suite_id}: {'；'.join(result.issues)}")
    self._refresh_simulation_acceptance_panel()
    if details:
        self._simulation_output_text.setPlainText("\n".join(details))
    total = len(results)
    if blocked:
        _set_simulation_message(
            self,
            f"环境预检完成：{total - blocked}/{total} 套就绪，{blocked} 套阻塞。",
            object_name="StatusWarningLabel",
            toast_level="WARN",
        )
    else:
        _set_simulation_message(self, f"环境预检完成：{total}/{total} 套全部就绪。", toast_level="OK")


def _on_simulation_execution_done(self, result: AcceptanceExecutionResult) -> None:
    acceptance = result.acceptance
    for preflight in acceptance.preflight:
        self._simulation_suite_states[preflight.suite_id]["preflight"] = "就绪" if preflight.available else "阻塞"

    if result.cancelled:
        run_state = "已取消"
        message = "无硬件验收已取消，相关子进程已清理。"
        object_name = "StatusWarningLabel"
        toast_level = "INFO"
    elif result.timed_out:
        run_state = "失败"
        message = "无硬件验收超时，相关子进程已清理。"
        object_name = "StatusErrorLabel"
        toast_level = "ERROR"
    elif acceptance.successful:
        run_state = "通过"
        junit = acceptance.junit
        message = (
            f"无硬件验收通过：{junit.tests} 个用例，跳过 {junit.skipped}，"
            f"耗时 {junit.duration_seconds:.1f} 秒。"
        )
        object_name = "MutedText"
        toast_level = "OK"
    else:
        run_state = "失败"
        junit = acceptance.junit
        if junit is None:
            message = f"无硬件验收失败：退出码 {acceptance.returncode}，未生成有效 JUnit 报告。"
        else:
            message = (
                f"无硬件验收失败：{junit.tests} 个用例，失败 {junit.failures + junit.errors}，"
                f"跳过 {junit.skipped}。"
            )
        object_name = "StatusErrorLabel"
        toast_level = "ERROR"

    for suite_id in self._simulation_active_suite_ids:
        self._simulation_suite_states[suite_id]["run"] = run_state
    self._refresh_simulation_acceptance_panel()
    output_parts = [result.output] if result.output else []
    output_parts.append(f"JUnit: {acceptance.junit_path}")
    self._simulation_output_text.setPlainText("\n".join(output_parts))
    _set_simulation_message(self, message, object_name=object_name, toast_level=toast_level)


def _on_simulation_execution_failed(self, message: str) -> None:
    state_key = "preflight" if self._simulation_active_preflight else "run"
    for suite_id in self._simulation_active_suite_ids:
        self._simulation_suite_states[suite_id][state_key] = "阻塞" if self._simulation_active_preflight else "失败"
    self._refresh_simulation_acceptance_panel()
    self._simulation_output_text.setPlainText(message)
    _set_simulation_message(
        self,
        f"无硬件验收执行异常：{message}",
        object_name="StatusErrorLabel",
        toast_level="ERROR",
    )


def _on_simulation_thread_finished(self) -> None:
    thread = self._simulation_thread
    self._simulation_thread = None
    self._set_simulation_running_state(False)
    self._simulation_active_suite_ids = ()
    self._simulation_active_preflight = False
    delete_later = getattr(thread, "deleteLater", None)
    if callable(delete_later):
        delete_later()


def _selected_simulation_report_path(self) -> Path | None:
    profile = self._simulation_profile
    if profile is None:
        return None
    runner = SimulationAcceptanceRunner(profile)
    suite_id = self._simulation_suite_combo.currentData() if hasattr(self, "_simulation_suite_combo") else None
    selected = runner.junit_path_for((str(suite_id),)) if suite_id else None
    if selected is not None and selected.is_file():
        return selected
    return runner.junit_path if runner.junit_path.is_file() else None


def _open_simulation_report_directory(self) -> None:
    report_path = _selected_simulation_report_path(self)
    if report_path is None:
        _set_simulation_message(
            self,
            "尚未生成无硬件验收 JUnit 报告。",
            object_name="StatusWarningLabel",
            toast_level="WARN",
        )
        return
    opened = _project_health_facade().QDesktopServices.openUrl(QUrl.fromLocalFile(str(report_path.parent)))
    if opened:
        _set_simulation_message(self, f"已打开验收报告目录：{report_path.parent}", toast_level="OK")
    else:
        _set_simulation_message(
            self,
            f"无法打开验收报告目录：{report_path.parent}",
            object_name="StatusErrorLabel",
            toast_level="ERROR",
        )


_SIMULATION_METHODS = (
    "_run_simulation_preflight",
    "_run_all_simulation_suites",
    "_run_selected_simulation_suite",
    "_cancel_simulation_acceptance",
    "_on_simulation_preflight_done",
    "_on_simulation_execution_done",
    "_on_simulation_execution_failed",
    "_on_simulation_thread_finished",
    "_open_simulation_report_directory",
)


def install_project_health_page_simulation_actions(page_cls) -> None:
    for name in _SIMULATION_METHODS:
        setattr(page_cls, name, globals()[name])


__all__ = ["install_project_health_page_simulation_actions"]
