"""Configuration and view-state presenter for hardware-free acceptance."""

from __future__ import annotations

import logging
from pathlib import Path
import sys

from PySide6.QtGui import QColor
from PySide6.QtWidgets import QTableWidgetItem

from yolov8.gui.widgets.gui_defaults import get_gui_default, get_gui_int_default
from yolov8.simulation.acceptance import (
    AcceptanceExecutionSettings,
    SimulationAcceptanceRunner,
    load_simulation_acceptance_profile,
    parse_junit_summary,
    resolve_simulation_profile_location,
)


logger = logging.getLogger(__name__)
_load_simulation_acceptance_profile = load_simulation_acceptance_profile

_STATE_COLORS = {
    "就绪": "#10B981",
    "通过": "#10B981",
    "阻塞": "#EF4444",
    "失败": "#EF4444",
    "运行中": "#3B82F6",
    "预检中": "#3B82F6",
    "已取消": "#F59E0B",
    "未预检": "#8B949E",
    "未运行": "#8B949E",
}


def _project_health_facade():
    module = sys.modules.get("yolov8.gui.widgets.project_health_page")
    if module is None:
        from yolov8.gui.widgets import project_health_page as module
    return module


def _simulation_profile_location(self):
    configured = Path(str(get_gui_default("project_health.simulation_acceptance.profile_path")))
    return resolve_simulation_profile_location(
        configured,
        explicit_project_root=self._project_root,
        current_directory=Path.cwd(),
        package_project_root=Path(__file__).resolve().parents[3],
    )


def _simulation_execution_settings() -> AcceptanceExecutionSettings:
    return AcceptanceExecutionSettings(
        poll_interval_seconds=(
            get_gui_int_default("project_health.simulation_acceptance.process_poll_interval_ms") / 1000.0
        ),
        terminate_timeout_seconds=(
            get_gui_int_default("project_health.simulation_acceptance.process_terminate_timeout_ms") / 1000.0
        ),
        output_max_chars=get_gui_int_default("project_health.simulation_acceptance.output_max_chars"),
    )


def _initialize_simulation_acceptance(self) -> None:
    self._simulation_profile = None
    self._simulation_profile_error = ""
    self._simulation_profile_source_required = False
    self._simulation_thread = None
    self._simulation_active_suite_ids: tuple[str, ...] = ()
    self._simulation_active_preflight = False
    self._simulation_suite_states: dict[str, dict[str, str]] = {}
    location = _simulation_profile_location(self)
    if location.source_workspace_required:
        self._simulation_profile_source_required = True
        self._simulation_profile_error = "当前安装环境不包含源码验收资源；无硬件验收仅在项目源码工作区中可运行。"
        logger.info("无硬件验收需要源码工作区: %s", location.path)
        return
    try:
        loader = getattr(_project_health_facade(), "load_simulation_acceptance_profile", _load_simulation_acceptance_profile)
        self._simulation_profile = loader(location.path)
    except Exception as exc:
        self._simulation_profile_error = str(exc)
        logger.warning("无硬件验收配置加载失败: %s", exc)
        return

    self._simulation_suite_states = {
        suite.suite_id: {"preflight": "未预检", "run": "未运行"}
        for suite in self._simulation_profile.suites
    }


def _set_simulation_message(
    self,
    message: str,
    *,
    object_name: str = "MutedText",
    toast_level: str | None = None,
) -> None:
    if hasattr(self, "_simulation_summary_lbl"):
        self._simulation_summary_lbl.setText(message)
        self._simulation_summary_lbl.setObjectName(object_name)
        self._simulation_summary_lbl.style().unpolish(self._simulation_summary_lbl)
        self._simulation_summary_lbl.style().polish(self._simulation_summary_lbl)
    if hasattr(self, "_status_lbl"):
        self._status_lbl.setText(message)
        self._status_lbl.setObjectName(object_name)
        self._status_lbl.style().unpolish(self._status_lbl)
        self._status_lbl.style().polish(self._status_lbl)
    if toast_level:
        _project_health_facade().ToastNotification.show_message(message, level=toast_level)


def _state_item(text: str) -> QTableWidgetItem:
    item = QTableWidgetItem(text)
    color = _STATE_COLORS.get(text)
    if color:
        item.setForeground(QColor(color))
    return item


def _refresh_simulation_acceptance_panel(self) -> None:
    if not hasattr(self, "_simulation_table"):
        return
    profile = self._simulation_profile
    current_suite_id = self._simulation_suite_combo.currentData()
    self._simulation_suite_combo.blockSignals(True)
    self._simulation_suite_combo.clear()
    if profile is None:
        for widget in self._simulation_detail_widgets:
            widget.setVisible(False)
        self._simulation_panel.setMaximumHeight(
            get_gui_int_default("project_health.simulation_acceptance.source_boundary_panel_max_height_px")
        )
        self._simulation_table.setRowCount(0)
        self._simulation_gap_table.setRowCount(0)
        self._simulation_suite_combo.blockSignals(False)
        if self._simulation_profile_source_required:
            message = self._simulation_profile_error
            object_name = "StatusWarningLabel"
        else:
            message = f"验收配置不可用：{self._simulation_profile_error or '未知错误'}"
            object_name = "StatusErrorLabel"
        self._simulation_summary_lbl.setText(message)
        self._simulation_summary_lbl.setObjectName(object_name)
        for button in (
            self._simulation_preflight_btn,
            self._simulation_run_all_btn,
            self._simulation_run_suite_btn,
            self._simulation_open_report_btn,
        ):
            button.setEnabled(False)
        return

    for widget in self._simulation_detail_widgets:
        widget.setVisible(True)
    self._simulation_panel.setMaximumHeight(self._simulation_panel_default_max_height)

    self._simulation_table.setRowCount(len(profile.suites))
    for row, suite in enumerate(profile.suites):
        self._simulation_suite_combo.addItem(suite.suite_id, suite.suite_id)
        state = self._simulation_suite_states[suite.suite_id]
        values = (
            QTableWidgetItem(suite.suite_id),
            _state_item(state["preflight"]),
            _state_item(state["run"]),
            QTableWidgetItem(str(suite.minimum_tests)),
            QTableWidgetItem(suite.description),
        )
        for column, item in enumerate(values):
            self._simulation_table.setItem(row, column, item)
    current_index = self._simulation_suite_combo.findData(current_suite_id)
    if current_index >= 0:
        self._simulation_suite_combo.setCurrentIndex(current_index)
    self._simulation_suite_combo.blockSignals(False)

    gap_rows = [(gap.category, target, gap.reason) for gap in profile.retained_gaps for target in gap.targets]
    self._simulation_gap_table.setRowCount(len(gap_rows))
    for row, values in enumerate(gap_rows):
        for column, value in enumerate(values):
            self._simulation_gap_table.setItem(row, column, QTableWidgetItem(str(value)))

    if not self._simulation_summary_lbl.text() or self._simulation_summary_lbl.text().startswith("正在加载"):
        self._simulation_summary_lbl.setText(
            f"{len(profile.suites)} 套验收，最低 {profile.pytest.minimum_tests} 个用例，"
            f"保留验证边界 {len(gap_rows)} 项。"
        )


def _refresh_latest_simulation_report(self) -> None:
    profile = self._simulation_profile
    if profile is None or not hasattr(self, "_simulation_summary_lbl"):
        return
    report_path = SimulationAcceptanceRunner(profile).junit_path
    if not report_path.is_file():
        return
    try:
        summary = parse_junit_summary(report_path)
    except Exception as exc:
        self._simulation_output_text.setPlainText(f"JUnit 报告解析失败：{exc}")
        return

    passed = bool(
        summary.tests >= profile.pytest.minimum_tests
        and summary.failures == 0
        and summary.errors == 0
        and summary.skipped <= profile.pytest.maximum_skipped
    )
    for state in self._simulation_suite_states.values():
        state["run"] = "通过" if passed else "失败"
    self._refresh_simulation_acceptance_panel()
    self._simulation_summary_lbl.setText(
        f"最近报告：{summary.tests} 个用例，失败 {summary.failures + summary.errors}，"
        f"跳过 {summary.skipped}，耗时 {summary.duration_seconds:.1f} 秒。"
    )
    self._simulation_output_text.setPlainText(str(report_path))


def _set_simulation_running_state(self, running: bool, *, preflight_only: bool = False) -> None:
    for button in (
        self._simulation_preflight_btn,
        self._simulation_run_all_btn,
        self._simulation_run_suite_btn,
        self._simulation_open_report_btn,
    ):
        button.setEnabled(not running and self._simulation_profile is not None)
    self._simulation_suite_combo.setEnabled(not running and self._simulation_profile is not None)
    self._simulation_cancel_btn.setEnabled(running)
    self._simulation_preflight_btn.setText("预检中..." if running and preflight_only else "环境预检")
    self._simulation_run_all_btn.setText("运行中..." if running and not preflight_only else "运行全部")


_PRESENTER_METHODS = (
    "_initialize_simulation_acceptance",
    "_refresh_simulation_acceptance_panel",
    "_refresh_latest_simulation_report",
    "_set_simulation_running_state",
)


def install_project_health_page_simulation_presenter(page_cls) -> None:
    for name in _PRESENTER_METHODS:
        setattr(page_cls, name, globals()[name])


__all__ = ["install_project_health_page_simulation_presenter"]
