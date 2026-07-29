#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""多站点批量任务报告汇总页。"""
from __future__ import annotations

import calendar
import logging
from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
    QComboBox,
)

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.gui.widgets.responsive_layout import ResponsiveFlowLayout
from yolov8.gui.widgets.yolo_support_panel import (
    create_yolo_support_panel,
    populate_yolo_support_panel,
)
from yolov8.utils.ops_feature_hub import (
    build_multi_site_batch_calendar,
    build_multi_site_batch_report_summary,
    export_multi_site_batch_report_bundle,
    list_multi_site_registry_groups,
)
from yolov8.utils.yolo_family_adapter import build_model_profile


logger = logging.getLogger(__name__)


class _SummaryCard(QFrame):
    def __init__(self, title: str, color: str, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(4)
        self._title = QLabel(title)
        self._title.setObjectName("MutedText")
        layout.addWidget(self._title)
        self.value_label = QLabel("--")
        self.value_label.setStyleSheet(f"color:{color}; font-size:22px; font-weight:800;")
        layout.addWidget(self.value_label)
        self.detail_label = QLabel("")
        self.detail_label.setObjectName("MutedText")
        self.detail_label.setWordWrap(True)
        layout.addWidget(self.detail_label)

    def set_value(self, value: str, detail: str = "") -> None:
        self.value_label.setText(value)
        self.detail_label.setText(detail)


class MultiSiteBatchReportPage(QWidget):
    """展示多站点批量任务成功率、失败原因、耗时与站点分布。"""

    def __init__(self, parent=None, project_root: Path | None = None) -> None:
        super().__init__(parent)
        self._config = GUIConfigManager()
        self._project_root = Path(project_root).resolve() if project_root else None
        self._summary = None
        self._calendar_entries = []
        self._navigation_context: dict = {}
        self._last_export_bundle = None
        self._last_open_path = ""
        self._build_ui()
        self._refresh_page()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        title_box = QVBoxLayout()
        title = QLabel("批量任务报告汇总页")
        title.setObjectName("PageTitle")
        title_box.addWidget(title)
        subtitle = QLabel("汇总每次批量执行的成功率、失败原因、耗时和站点分布，便于运维复盘批次质量。")
        subtitle.setObjectName("MutedText")
        subtitle.setWordWrap(True)
        title_box.addWidget(subtitle)
        root.addLayout(title_box)
        header = ResponsiveFlowLayout(horizontal_spacing=8, vertical_spacing=8)

        self._task_type_combo = QComboBox()
        self._task_type_combo.addItem("全部类型", "")
        self._task_type_combo.addItem("批量同步", "sync")
        self._task_type_combo.addItem("批量巡检", "inspection")
        self._task_type_combo.addItem("批量备份", "backup")
        self._task_type_combo.addItem("批量验证", "validate")
        header.addWidget(self._task_type_combo)

        self._group_combo = QComboBox()
        header.addWidget(self._group_combo)

        self._days_spin = QSpinBox()
        self._days_spin.setRange(1, 365)
        self._days_spin.setValue(30)
        header.addWidget(self._days_spin)

        self._refresh_btn = QPushButton("生成汇总")
        self._refresh_btn.setObjectName("BtnPrimary")
        self._refresh_btn.clicked.connect(self._refresh_page)
        header.addWidget(self._refresh_btn)

        self._open_btn = QPushButton("打开最近报告")
        self._open_btn.setObjectName("BtnSecondary")
        self._open_btn.clicked.connect(self._open_last_report)
        header.addWidget(self._open_btn)

        self._export_btn = QPushButton("导出 HTML/PDF")
        self._export_btn.setObjectName("BtnSecondary")
        self._export_btn.clicked.connect(self._export_bundle)
        header.addWidget(self._export_btn)
        root.addLayout(header)

        cards = QGridLayout()
        cards.setHorizontalSpacing(10)
        cards.setVerticalSpacing(10)
        self._task_card = _SummaryCard("任务数", "#00E5FF")
        self._success_card = _SummaryCard("整体成功率", "#22C55E")
        self._failure_card = _SummaryCard("失败总数", "#EF4444")
        self._duration_card = _SummaryCard("平均耗时", "#F59E0B")
        cards.addWidget(self._task_card, 0, 0)
        cards.addWidget(self._success_card, 0, 1)
        cards.addWidget(self._failure_card, 0, 2)
        cards.addWidget(self._duration_card, 0, 3)
        root.addLayout(cards)

        self._summary_table = QTableWidget(0, 7)
        self._summary_table.setObjectName("DataTable")
        self._summary_table.setHorizontalHeaderLabels(["时间", "任务类型", "分组", "站点数", "成功率", "失败数", "失败原因"])
        self._summary_table.verticalHeader().setVisible(False)
        self._summary_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._summary_table.setAlternatingRowColors(True)
        self._summary_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        root.addWidget(self._summary_table, 1)

        calendar_title = QLabel("批量任务日历视图")
        calendar_title.setObjectName("SectionTitle")
        root.addWidget(calendar_title)

        self._calendar_month_table = QTableWidget(0, 7)
        self._calendar_month_table.setObjectName("DataTable")
        self._calendar_month_table.setHorizontalHeaderLabels(["一", "二", "三", "四", "五", "六", "日"])
        self._calendar_month_table.verticalHeader().setVisible(False)
        self._calendar_month_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._calendar_month_table.setAlternatingRowColors(True)
        self._calendar_month_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        root.addWidget(self._calendar_month_table, 1)

        self._calendar_table = QTableWidget(0, 8)
        self._calendar_table.setObjectName("DataTable")
        self._calendar_table.setHorizontalHeaderLabels(["日期", "时间", "类型", "标题", "状态", "分组", "优先级", "报告"])
        self._calendar_table.verticalHeader().setVisible(False)
        self._calendar_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._calendar_table.setAlternatingRowColors(True)
        self._calendar_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        root.addWidget(self._calendar_table, 1)

        lower = QGridLayout()
        lower.setHorizontalSpacing(10)
        lower.setVerticalSpacing(10)

        self._failure_table = QTableWidget(0, 2)
        self._failure_table.setObjectName("DataTable")
        self._failure_table.setHorizontalHeaderLabels(["失败原因", "次数"])
        self._failure_table.verticalHeader().setVisible(False)
        self._failure_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._failure_table.setAlternatingRowColors(True)
        self._failure_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        lower.addWidget(self._failure_table, 0, 0)

        self._group_table = QTableWidget(0, 2)
        self._group_table.setObjectName("DataTable")
        self._group_table.setHorizontalHeaderLabels(["分组", "站次"])
        self._group_table.verticalHeader().setVisible(False)
        self._group_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._group_table.setAlternatingRowColors(True)
        self._group_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        lower.addWidget(self._group_table, 0, 1)
        root.addLayout(lower)

        self._detail_text = QTextEdit()
        self._detail_text.setObjectName("CodeDisplay")
        self._detail_text.setReadOnly(True)
        root.addWidget(self._detail_text, 1)
        root.addWidget(
            create_yolo_support_panel(
                self,
                self._refresh_support_panel,
                title="YOLO 支持矩阵",
                button_text="刷新支持矩阵",
                summary_text="正在读取批量报告分析当前模型的家族与任务能力...",
            )
        )

        self._status_lbl = QLabel("等待生成批量任务汇总。")
        self._status_lbl.setObjectName("MutedText")
        root.addWidget(self._status_lbl)

    def _current_group(self) -> str:
        return str(self._group_combo.currentData() or "")

    def _set_status(self, text: str, object_name: str = "MutedText") -> None:
        self._status_lbl.setText(text)
        self._status_lbl.setStyleSheet("")
        self._status_lbl.setObjectName(object_name)
        self._status_lbl.style().unpolish(self._status_lbl)
        self._status_lbl.style().polish(self._status_lbl)

    def _set_empty_summary_view(self, message: str) -> None:
        self._summary = None
        self._calendar_entries = []
        self._last_open_path = ""
        self._task_card.set_value("0", "暂无可汇总任务")
        self._success_card.set_value("0.00%", "暂无成功率数据")
        self._failure_card.set_value("0", "暂无失败原因数据")
        self._duration_card.set_value("0.00s", "暂无耗时数据")
        for table in (
            self._summary_table,
            self._calendar_month_table,
            self._calendar_table,
            self._failure_table,
            self._group_table,
        ):
            table.setRowCount(0)
        self._detail_text.setPlainText(f"批量任务报告汇总失败：{message}")

    def _report_action_error(self, action_label: str, exc: Exception, *, reset_view: bool = False) -> None:
        logger.exception("[MultiSiteBatchReport] %s failed", action_label)
        message = f"{action_label}失败：{exc}"
        if reset_view:
            self._set_empty_summary_view(str(exc))
        self._set_status(message, "StatusErrorLabel")
        ToastNotification.show_message(message, level="ERROR")

    def apply_navigation_context(self, context: dict | None) -> None:
        self._navigation_context = dict(context or {})
        group_name = str(self._navigation_context.get("group_name", "") or self._navigation_context.get("site_group", "") or "")
        if group_name:
            index = self._group_combo.findData(group_name)
            if index >= 0:
                self._group_combo.setCurrentIndex(index)
        self._apply_navigation_context()

    def _apply_navigation_context(self) -> bool:
        context = self._navigation_context
        if not context or self._summary is None:
            return False
        target_task_id = str(context.get("task_id", "") or context.get("source_id", "") or "")
        target_group = str(context.get("group_name", "") or context.get("site_group", "") or "")
        target_site = str(context.get("site_name", "") or context.get("source_label", "") or "")
        best_row = -1
        best_score = 0
        for row_index, item in enumerate(self._summary.rows):
            payload = item if isinstance(item, dict) else item.__dict__
            score = 0
            if target_task_id and str(payload.get("task_id", "") or "") == target_task_id:
                score = max(score, 180)
            if target_group and target_group in str(payload.get("site_group", "") or ""):
                score = max(score, 120)
            report_path = str(payload.get("report_path", "") or "")
            if target_site and target_site in report_path:
                score = max(score, 80)
            if score > best_score:
                best_score = score
                best_row = row_index
        if best_row < 0 or best_score <= 0:
            return False
        self._summary_table.selectRow(best_row)
        self._set_status(f"已根据深链上下文定位到批量任务：{best_row + 1}")
        return True

    def _refresh_group_filters(self) -> None:
        current_group = self._current_group()
        groups = list_multi_site_registry_groups(project_root=self._project_root, enabled_only=False)
        self._group_combo.blockSignals(True)
        try:
            self._group_combo.clear()
            self._group_combo.addItem("全部站点", "")
            for item in groups:
                self._group_combo.addItem(item, item)
            index = self._group_combo.findData(current_group)
            if index >= 0:
                self._group_combo.setCurrentIndex(index)
        finally:
            self._group_combo.blockSignals(False)

    def _populate_calendar_month(self) -> None:
        entries = list(self._calendar_entries or [])
        if not entries:
            self._calendar_month_table.setRowCount(0)
            return
        latest_date = max(str((entry if isinstance(entry, dict) else entry.__dict__).get("date_label", "")) for entry in entries)
        if len(latest_date) < 7:
            self._calendar_month_table.setRowCount(0)
            return
        year = int(latest_date[:4])
        month = int(latest_date[5:7])
        month_matrix = calendar.Calendar(firstweekday=0).monthdayscalendar(year, month)
        day_stats: dict[str, dict[str, int]] = {}
        for entry in entries:
            payload = entry if isinstance(entry, dict) else entry.__dict__
            date_label = str(payload.get("date_label", ""))
            stats = day_stats.setdefault(date_label, {"total": 0, "retry": 0, "history": 0})
            stats["total"] += 1
            entry_type = str(payload.get("entry_type", ""))
            if entry_type == "队列/重试":
                stats["retry"] += 1
            elif entry_type == "历史执行":
                stats["history"] += 1
        self._calendar_month_table.setRowCount(len(month_matrix))
        for row, week in enumerate(month_matrix):
            for col, day in enumerate(week):
                if day <= 0:
                    self._calendar_month_table.setItem(row, col, QTableWidgetItem(""))
                    continue
                key = f"{year:04d}-{month:02d}-{day:02d}"
                stats = day_stats.get(key, {})
                total = int(stats.get("total", 0))
                retry = int(stats.get("retry", 0))
                history = int(stats.get("history", 0))
                lines = [str(day)]
                if total:
                    lines.append(f"总{total}")
                if retry:
                    lines.append(f"重{retry}")
                if history:
                    lines.append(f"执{history}")
                item = QTableWidgetItem("\n".join(lines))
                if retry >= 2:
                    item.setBackground(QColor("#7F1D1D"))
                elif total >= 3:
                    item.setBackground(QColor("#164E63"))
                self._calendar_month_table.setItem(row, col, item)

    def _refresh_page(self) -> None:
        try:
            self._refresh_group_filters()
            self._summary = build_multi_site_batch_report_summary(
                project_root=self._project_root,
                task_type=str(self._task_type_combo.currentData() or ""),
                site_group=self._current_group(),
                days=self._days_spin.value(),
            )
            self._calendar_entries = build_multi_site_batch_calendar(
                project_root=self._project_root,
                days=self._days_spin.value(),
                site_group=self._current_group(),
            )
        except Exception as exc:
            self._report_action_error("生成批量任务汇总", exc, reset_view=True)
            return

        self._last_open_path = self._summary.markdown_path
        self._task_card.set_value(str(self._summary.task_count), f"覆盖 {self._summary.total_sites} 站次")
        self._success_card.set_value(f"{self._summary.success_rate:.2f}%", f"最近任务：{self._summary.latest_task_id or '无'}")
        self._failure_card.set_value(str(self._summary.total_failures), "按失败站点数累计")
        self._duration_card.set_value(f"{self._summary.avg_duration_seconds:.2f}s", "平均单批耗时")

        self._summary_table.setRowCount(0)
        for row_index, row in enumerate(self._summary.rows):
            payload = row if isinstance(row, dict) else row.__dict__
            self._summary_table.insertRow(row_index)
            values = [
                payload.get("created_at", "-"),
                payload.get("task_type", "-"),
                payload.get("site_group", "-"),
                str(payload.get("total_sites", 0)),
                f"{float(payload.get('success_rate', 0.0)):.2f}%",
                str(payload.get("failed_count", 0)),
                payload.get("top_failure_reason", "") or "无",
            ]
            for col, value in enumerate(values):
                self._summary_table.setItem(row_index, col, QTableWidgetItem(str(value)))

        self._calendar_table.setRowCount(0)
        for row_index, entry in enumerate(self._calendar_entries[:80]):
            payload = entry if isinstance(entry, dict) else entry.__dict__
            self._calendar_table.insertRow(row_index)
            values = [
                payload.get("date_label", "-"),
                payload.get("time_label", "-"),
                payload.get("entry_type", "-"),
                payload.get("title", "-"),
                payload.get("status", "-"),
                payload.get("site_group", "-"),
                str(payload.get("priority", 5)),
                payload.get("report_path", "") or "-",
            ]
            for col, value in enumerate(values):
                self._calendar_table.setItem(row_index, col, QTableWidgetItem(str(value)))
        self._populate_calendar_month()

        self._failure_table.setRowCount(0)
        for row_index, row in enumerate(self._summary.failure_reasons):
            self._failure_table.insertRow(row_index)
            self._failure_table.setItem(row_index, 0, QTableWidgetItem(str(row.get("reason", "未知失败"))))
            self._failure_table.setItem(row_index, 1, QTableWidgetItem(str(row.get("count", 0))))

        self._group_table.setRowCount(0)
        for row_index, (group_name, count) in enumerate(sorted(self._summary.group_distribution.items(), key=lambda pair: (-pair[1], pair[0]))):
            self._group_table.insertRow(row_index)
            self._group_table.setItem(row_index, 0, QTableWidgetItem(str(group_name)))
            self._group_table.setItem(row_index, 1, QTableWidgetItem(str(count)))

        detail_lines = [
            "批量任务汇总说明：",
            "- 整体成功率按所有任务的成功站点数 / 覆盖站点数计算。",
            "- 失败原因来自任务内失败站点的摘要，适合快速定位批次短板。",
            "- 站点分布用于观察问题是否集中在某个区域或某个站点组。",
            "- 日历视图会合并未来排程、队列重试窗口和历史执行记录。",
            "",
            f"- 汇总报告：{self._summary.markdown_path}",
            f"- JSON 索引：{self._summary.json_path}",
            f"- 日历条目：{len(self._calendar_entries)} 条",
        ]
        if self._summary.failure_reasons:
            detail_lines.append(f"- Top 失败原因：{self._summary.failure_reasons[0]['reason']}")
        if self._last_export_bundle is not None:
            detail_lines.extend(
                [
                    "",
                    "最近导出：",
                    f"- 导出目录：{getattr(self._last_export_bundle, 'bundle_dir', '-')}",
                    f"- HTML：{getattr(self._last_export_bundle, 'html_path', '-')}",
                    f"- PDF：{getattr(self._last_export_bundle, 'pdf_path', '-')}",
                ]
            )
        self._detail_text.setPlainText("\n".join(detail_lines))
        self._refresh_support_panel()
        if not self._apply_navigation_context():
            self._set_status(f"批量任务汇总已生成：{self._summary.task_count} 条任务记录。")

    def _refresh_support_panel(self) -> None:
        model_path = self._config.get_model_path()
        profile = build_model_profile(model_path, config=self._config)
        populate_yolo_support_panel(
            getattr(self, "_support_table", None),
            getattr(self, "_support_summary_lbl", None),
            config=self._config,
            current_profile=profile,
            summary_prefix="当前批量报告复盘链已纳入",
        )

    def _export_bundle(self) -> None:
        try:
            bundle = export_multi_site_batch_report_bundle(
                project_root=self._project_root,
                task_type=str(self._task_type_combo.currentData() or ""),
                site_group=self._current_group(),
                days=self._days_spin.value(),
            )
        except Exception as exc:
            self._report_action_error("导出批量任务报告", exc)
            return
        self._last_export_bundle = bundle
        self._refresh_page()
        self._last_open_path = str(getattr(bundle, "html_path", "") or getattr(bundle, "manifest_path", "") or "")
        self._set_status(f"批量任务报告已导出：{getattr(bundle, 'bundle_dir', '-')}")
        ToastNotification.show_message("批量任务 HTML/PDF 导出已完成。", level="OK")

    def _open_last_report(self) -> None:
        if not self._last_open_path:
            message = "暂无可打开的批量汇总报告。"
            self._set_status(message, "StatusWarningLabel")
            ToastNotification.show_message(message, level="WARN")
            return
        path = Path(self._last_open_path)
        if not path.exists():
            message = "最近批量汇总报告不存在，请重新生成。"
            self._set_status(message, "StatusErrorLabel")
            ToastNotification.show_message(message, level="ERROR")
            return
        if QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            ToastNotification.show_message("已打开最近批量汇总报告。", level="OK")
        else:
            message = "打开批量汇总报告失败，请检查系统权限。"
            self._set_status(message, "StatusErrorLabel")
            ToastNotification.show_message(message, level="ERROR")


__all__ = ["MultiSiteBatchReportPage"]
