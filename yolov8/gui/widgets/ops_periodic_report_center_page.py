#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""运维周报/月报中心。"""
from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFrame,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.gui.widgets.responsive_layout import ResponsiveFlowLayout
from yolov8.utils.ops_feature_hub import (
    archive_ops_periodic_digest_report,
    export_ops_periodic_digest_bundle,
    generate_ops_periodic_digest_report,
    list_multi_site_registry_groups,
    list_multi_site_registry_sites,
    list_ops_periodic_digest_reports,
    list_ops_periodic_digest_schedules,
    record_ops_periodic_digest_distribution,
    run_due_ops_periodic_digest_schedules,
    save_ops_periodic_digest_schedule,
    update_ops_periodic_digest_report,
)


logger = logging.getLogger(__name__)


def _value(obj, key: str, default=""):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _report_type_label(period_type: str) -> str:
    return "月报" if str(period_type or "").lower() == "monthly" else "周报"


class OpsPeriodicReportCenterPage(QWidget):
    """汇总周报/月报台账，并补齐自动运营、归档、签收和分发闭环。"""

    def __init__(self, parent=None, project_root: Path | None = None) -> None:
        super().__init__(parent)
        self._project_root = Path(project_root).resolve() if project_root else None
        self._reports = []
        self._schedules = []
        self._last_open_path = ""
        self._build_ui()
        self._refresh_site_filters()
        self._refresh_reports()

    def _set_status(self, text: str, object_name: str = "MutedText") -> None:
        self._status_lbl.setText(text)
        self._status_lbl.setStyleSheet("")
        self._status_lbl.setObjectName(object_name)
        self._status_lbl.style().unpolish(self._status_lbl)
        self._status_lbl.style().polish(self._status_lbl)

    def _set_empty_report_view(self, message: str) -> None:
        self._reports = []
        self._schedules = []
        self._last_open_path = ""
        self._table.setRowCount(0)
        self._schedule_table.setRowCount(0)
        self._summary_lbl.setText(f"刷新周报/月报台账失败：{message}")
        self._detail_text.setPlainText(f"周报/月报台账刷新失败：{message}")

    def _report_action_error(self, action_label: str, exc: Exception, *, reset_view: bool = False) -> None:
        logger.exception("[OpsPeriodicReportCenter] %s failed", action_label)
        message = f"{action_label}失败：{exc}"
        if reset_view:
            self._set_empty_report_view(str(exc))
        self._set_status(message, "StatusErrorLabel")
        ToastNotification.show_message(message, level="ERROR")

    def _report_action_warning(self, message: str) -> None:
        self._set_status(message, "StatusWarningLabel")
        ToastNotification.show_message(message, level="WARN")

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        title_box = QVBoxLayout()
        title = QLabel("周报/月报中心")
        title.setObjectName("PageTitle")
        title_box.addWidget(title)
        subtitle = QLabel("支持定时生成、站点筛选、自动归档、批量导出、签收状态和分发记录，形成可交付的运维台账。")
        subtitle.setObjectName("MutedText")
        subtitle.setWordWrap(True)
        title_box.addWidget(subtitle)
        root.addLayout(title_box)

        toolbar = ResponsiveFlowLayout(horizontal_spacing=8, vertical_spacing=8)

        self._period_combo = QComboBox()
        self._period_combo.addItem("全部周期", "全部")
        self._period_combo.addItem("周报", "weekly")
        self._period_combo.addItem("月报", "monthly")
        self._period_combo.currentIndexChanged.connect(self._refresh_reports)
        toolbar.addWidget(self._period_combo)

        self._site_combo = QComboBox()
        self._site_combo.currentIndexChanged.connect(self._refresh_reports)
        toolbar.addWidget(self._site_combo)

        for text, callback, primary in (
            ("生成周报", self._generate_weekly, True),
            ("生成月报", self._generate_monthly, False),
            ("保存排程", self._save_schedule, False),
            ("运行到期排程", self._run_due_schedules, False),
            ("刷新台账", self._refresh_reports, False),
        ):
            btn = QPushButton(text)
            btn.setObjectName("BtnPrimary" if primary else "BtnSecondary")
            btn.clicked.connect(callback)
            toolbar.addWidget(btn)
        root.addLayout(toolbar)

        action_bar = ResponsiveFlowLayout(horizontal_spacing=8, vertical_spacing=8)
        for text, callback in (
            ("打开选中报告", self._open_selected_report),
            ("批量导出", self._export_selected_reports),
            ("签收选中", self._sign_selected_reports),
            ("记录分发", self._record_distribution),
            ("归档选中", self._archive_selected_reports),
        ):
            btn = QPushButton(text)
            btn.setObjectName("BtnSecondary")
            btn.clicked.connect(callback)
            action_bar.addWidget(btn)
        root.addLayout(action_bar)

        self._summary_lbl = QLabel("等待生成周报/月报。")
        self._summary_lbl.setObjectName("SectionTitle")
        root.addWidget(self._summary_lbl)

        table_card = QFrame()
        table_card.setObjectName("Card")
        table_layout = QVBoxLayout(table_card)
        table_layout.setContentsMargins(10, 10, 10, 10)
        self._table = QTableWidget(0, 11)
        self._table.setObjectName("DataTable")
        self._table.setHorizontalHeaderLabels(
            ["类型", "站点范围", "生成时间", "统计周期", "运行守护", "健康联动", "批量失败", "验收/验证", "签收", "归档", "分发"]
        )
        self._table.verticalHeader().setVisible(False)
        self._table.setAlternatingRowColors(True)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._table.itemSelectionChanged.connect(self._refresh_detail)
        table_layout.addWidget(self._table)
        root.addWidget(table_card, 2)

        schedule_card = QFrame()
        schedule_card.setObjectName("Card")
        schedule_layout = QVBoxLayout(schedule_card)
        schedule_layout.setContentsMargins(10, 10, 10, 10)
        schedule_title = QLabel("自动运营排程")
        schedule_title.setObjectName("SectionTitle")
        schedule_layout.addWidget(schedule_title)
        self._schedule_table = QTableWidget(0, 6)
        self._schedule_table.setObjectName("DataTable")
        self._schedule_table.setHorizontalHeaderLabels(["排程", "站点范围", "时间", "自动归档", "上次生成", "下次执行"])
        self._schedule_table.verticalHeader().setVisible(False)
        self._schedule_table.setAlternatingRowColors(True)
        self._schedule_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._schedule_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        schedule_layout.addWidget(self._schedule_table)
        root.addWidget(schedule_card, 1)

        self._detail_text = QTextEdit()
        self._detail_text.setObjectName("CodeDisplay")
        self._detail_text.setReadOnly(True)
        root.addWidget(self._detail_text, 1)

        self._status_lbl = QLabel("等待生成周报/月报。")
        self._status_lbl.setObjectName("MutedText")
        root.addWidget(self._status_lbl)

    def _current_period(self) -> str:
        return str(self._period_combo.currentData() or "全部")

    def _current_site_filter(self) -> str:
        return str(self._site_combo.currentData() or "")

    def _refresh_site_filters(self) -> None:
        current = self._current_site_filter()
        self._site_combo.blockSignals(True)
        self._site_combo.clear()
        self._site_combo.addItem("全部站点", "")
        try:
            for group in list_multi_site_registry_groups(project_root=self._project_root):
                if group:
                    self._site_combo.addItem(f"区域：{group}", f"group:{group}")
            for site in list_multi_site_registry_sites(project_root=self._project_root):
                site_id = str(_value(site, "site_id", "") or "")
                site_name = str(_value(site, "site_name", "") or site_id)
                if site_id:
                    self._site_combo.addItem(f"站点：{site_name}", f"site:{site_id}")
        except Exception as exc:
            logger.warning("Failed to refresh periodic-report site filters: %s", exc)
        index = self._site_combo.findData(current)
        if index >= 0:
            self._site_combo.setCurrentIndex(index)
        self._site_combo.blockSignals(False)

    def _selected_report(self):
        rows = sorted({item.row() for item in self._table.selectedItems()})
        if not rows or rows[0] >= len(self._reports):
            return None
        return self._reports[rows[0]]

    def _selected_report_ids(self) -> list[str]:
        ids: list[str] = []
        for row in sorted({item.row() for item in self._table.selectedItems()}):
            if row >= len(self._reports):
                continue
            report_id = str(_value(self._reports[row], "report_id", "") or "")
            if report_id:
                ids.append(report_id)
        return ids

    def _refresh_reports(self) -> None:
        try:
            period = self._current_period()
            site_filter = self._current_site_filter()
            self._reports = list(
                list_ops_periodic_digest_reports(
                    project_root=self._project_root,
                    period_type=period,
                    site_filter=site_filter,
                    include_archived=True,
                )
            )
            self._table.setRowCount(len(self._reports))
            for row, report in enumerate(self._reports):
                distribution_total = len(list(_value(report, "distribution_records", []) or []))
                values = [
                    _report_type_label(str(_value(report, "period_type", ""))),
                    _value(report, "site_scope_label", "全部站点"),
                    _value(report, "generated_at", "-"),
                    _value(report, "period_label", "-"),
                    str(_value(report, "runtime_guard_total", 0)),
                    str(_value(report, "health_prediction_total", 0)),
                    str(_value(report, "batch_failure_total", 0)),
                    f"{_value(report, 'acceptance_total', 0)} / {_value(report, 'validation_total', 0)}",
                    _value(report, "signoff_status", "待签收"),
                    "已归档" if bool(_value(report, "archived", False)) else "未归档",
                    f"{distribution_total} 次",
                ]
                for col, value in enumerate(values):
                    item = QTableWidgetItem(str(value))
                    if col == 0:
                        item.setData(Qt.ItemDataRole.UserRole, str(_value(report, "report_id", "") or ""))
                    self._table.setItem(row, col, item)
            if self._reports:
                self._table.selectRow(0)
            self._refresh_schedules()
            self._summary_lbl.setText(
                f"周报/月报台账 {len(self._reports)} 份，站点范围：{self._site_combo.currentText() or '全部站点'}。"
            )
            self._refresh_detail()
        except Exception as exc:
            self._report_action_error("刷新周报/月报台账", exc, reset_view=True)

    def _refresh_schedules(self) -> None:
        self._schedules = list(list_ops_periodic_digest_schedules(project_root=self._project_root))
        self._schedule_table.setRowCount(len(self._schedules))
        for row, schedule in enumerate(self._schedules):
            values = [
                _report_type_label(str(_value(schedule, "period_type", ""))),
                _value(schedule, "site_scope_label", "全部站点"),
                f"{int(_value(schedule, 'hour', 9) or 9):02d}:{int(_value(schedule, 'minute', 0) or 0):02d}",
                "是" if bool(_value(schedule, "auto_archive", True)) else "否",
                _value(schedule, "last_run_at", "-") or "-",
                _value(schedule, "next_run_at", "-") or "-",
            ]
            for col, value in enumerate(values):
                self._schedule_table.setItem(row, col, QTableWidgetItem(str(value)))

    def _refresh_detail(self) -> None:
        report = self._selected_report()
        lines = [
            "周报/月报中心说明：",
            "- 周报默认覆盖近 7 天，月报默认覆盖近 30 天。",
            "- 支持按站点或区域生成独立交付材料，也支持批量导出与归档留存。",
            "- 签收和分发记录会写回台账，方便后续追责与复盘。",
            "",
        ]
        if report is not None:
            distribution_records = list(_value(report, "distribution_records", []) or [])
            lines.extend(
                [
                    "当前报告：",
                    f"- 类型：{_report_type_label(str(_value(report, 'period_type', '')))}",
                    f"- 站点范围：{_value(report, 'site_scope_label', '全部站点')}",
                    f"- 生成时间：{_value(report, 'generated_at', '-')}",
                    f"- 统计周期：{_value(report, 'period_label', '-')}",
                    f"- 运行守护：{_value(report, 'runtime_guard_total', 0)} 次",
                    f"- 健康联动：{_value(report, 'health_prediction_total', 0)} 次",
                    f"- 上线观察：{_value(report, 'observation_total', 0)} 次",
                    f"- 批量失败：{_value(report, 'batch_failure_total', 0)} 个站点",
                    f"- 验收/验证：{_value(report, 'acceptance_total', 0)} / {_value(report, 'validation_total', 0)}",
                    f"- 签收状态：{_value(report, 'signoff_status', '待签收')} / {_value(report, 'signed_by', '-') or '-'}",
                    f"- 归档状态：{'已归档' if bool(_value(report, 'archived', False)) else '未归档'}",
                    f"- Markdown：{_value(report, 'markdown_path', '-')}",
                    f"- HTML：{_value(report, 'html_path', '-')}",
                    f"- PDF：{_value(report, 'pdf_path', '-')}",
                ]
            )
            summary_items = list(_value(report, "summary_items", []) or [])
            if summary_items:
                lines.extend(["", "摘要：", *[f"- {item}" for item in summary_items]])
            if distribution_records:
                lines.extend(["", "分发记录："])
                for item in distribution_records[:8]:
                    lines.append(
                        f"- {item.get('distributed_at', '-')} / {item.get('channel', '-')} / {item.get('recipient', '-')} / {item.get('note', '')}"
                    )
        else:
            lines.extend(["当前报告：", "- 暂无可查看的周报/月报。"])
        self._detail_text.setPlainText("\n".join(lines))
        self._set_status("周报/月报台账已刷新。")

    def _generate_report(self, period_type: str) -> None:
        try:
            report = generate_ops_periodic_digest_report(
                period_type=period_type,
                project_root=self._project_root,
                site_filter=self._current_site_filter(),
            )
        except Exception as exc:
            self._report_action_error(f"生成{_report_type_label(period_type)}", exc)
            return
        self._last_open_path = report.pdf_path or report.html_path or report.markdown_path
        self._refresh_reports()
        self._set_status(f"{_report_type_label(period_type)}已生成。")
        ToastNotification.show_message(f"{_report_type_label(period_type)}已生成。", level="OK")

    def _generate_weekly(self) -> None:
        self._generate_report("weekly")

    def _generate_monthly(self) -> None:
        self._generate_report("monthly")

    def _save_schedule(self) -> None:
        period = self._current_period()
        if period not in {"weekly", "monthly"}:
            period = "weekly"
        try:
            schedule = save_ops_periodic_digest_schedule(
                project_root=self._project_root,
                period_type=period,
                site_filter=self._current_site_filter(),
                hour=9,
                minute=0,
                auto_archive=True,
                distribution_targets=["现场团队"],
                note="GUI 周报/月报中心创建",
            )
            self._refresh_schedules()
        except Exception as exc:
            self._report_action_error("保存周报/月报排程", exc)
            return
        self._set_status(f"已保存{_report_type_label(schedule.period_type)}排程。")
        ToastNotification.show_message(f"已保存{_report_type_label(schedule.period_type)}排程。", level="OK")

    def _run_due_schedules(self) -> None:
        try:
            reports = run_due_ops_periodic_digest_schedules(project_root=self._project_root)
        except Exception as exc:
            self._report_action_error("运行到期周报/月报排程", exc)
            return
        self._refresh_reports()
        self._set_status(f"已运行到期排程，生成 {len(reports)} 份报告。")
        ToastNotification.show_message(f"已运行到期排程，生成 {len(reports)} 份报告。", level="OK")

    def _open_selected_report(self) -> None:
        report = self._selected_report()
        if report is None:
            self._report_action_warning("请先选择一份报告。")
            return
        path = Path(str(_value(report, "pdf_path", "") or _value(report, "html_path", "") or _value(report, "markdown_path", "")))
        if not path.exists():
            message = "报告文件不存在，请重新生成。"
            self._set_status(message, "StatusErrorLabel")
            ToastNotification.show_message(message, level="ERROR")
            return
        self._last_open_path = str(path)
        if QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            self._set_status("已打开周报/月报。")
            ToastNotification.show_message("已打开周报/月报。", level="OK")
        else:
            message = "打开报告失败，请检查系统权限。"
            self._set_status(message, "StatusErrorLabel")
            ToastNotification.show_message(message, level="ERROR")

    def _export_selected_reports(self) -> None:
        ids = self._selected_report_ids()
        try:
            payload = export_ops_periodic_digest_bundle(
                ids or None,
                project_root=self._project_root,
                period_type=self._current_period(),
                site_filter=self._current_site_filter(),
            )
        except Exception as exc:
            self._report_action_error("导出周报/月报", exc)
            return
        self._last_open_path = str(payload.get("zip_path", "") or payload.get("bundle_dir", ""))
        self._set_status(f"已导出 {payload.get('report_total', 0)} 份周报/月报。")
        ToastNotification.show_message(f"已导出 {payload.get('report_total', 0)} 份周报/月报。", level="OK")

    def _sign_selected_reports(self) -> None:
        ids = self._selected_report_ids()
        if not ids:
            self._report_action_warning("请先选择要签收的报告。")
            return
        try:
            for report_id in ids:
                update_ops_periodic_digest_report(
                    report_id,
                    project_root=self._project_root,
                    signoff_status="已签收",
                    signed_by="现场负责人",
                )
        except Exception as exc:
            self._report_action_error("签收周报/月报", exc)
            return
        self._refresh_reports()
        self._set_status(f"已签收 {len(ids)} 份报告。")
        ToastNotification.show_message(f"已签收 {len(ids)} 份报告。", level="OK")

    def _record_distribution(self) -> None:
        ids = self._selected_report_ids()
        if not ids:
            self._report_action_warning("请先选择要记录分发的报告。")
            return
        try:
            for report_id in ids:
                record_ops_periodic_digest_distribution(
                    report_id,
                    project_root=self._project_root,
                    channel="GUI记录",
                    recipient="现场团队",
                    note="已在周报/月报中心记录分发",
                )
        except Exception as exc:
            self._report_action_error("记录周报/月报分发", exc)
            return
        self._refresh_reports()
        self._set_status(f"已记录 {len(ids)} 份报告的分发状态。")
        ToastNotification.show_message(f"已记录 {len(ids)} 份报告的分发状态。", level="OK")

    def _archive_selected_reports(self) -> None:
        ids = self._selected_report_ids()
        if not ids:
            self._report_action_warning("请先选择要归档的报告。")
            return
        try:
            for report_id in ids:
                archive_ops_periodic_digest_report(report_id, project_root=self._project_root)
        except Exception as exc:
            self._report_action_error("归档周报/月报", exc)
            return
        self._refresh_reports()
        self._set_status(f"已归档 {len(ids)} 份报告。")
        ToastNotification.show_message(f"已归档 {len(ids)} 份报告。", level="OK")


__all__ = ["OpsPeriodicReportCenterPage"]
