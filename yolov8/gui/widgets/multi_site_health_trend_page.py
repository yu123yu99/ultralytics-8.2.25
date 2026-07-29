#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""多站点健康趋势页。"""
from __future__ import annotations

import calendar
from itertools import pairwise
import logging
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from yolov8.config.config_utils import GUIConfigManager
from yolov8.apps.notification_delivery import notification_delivery_status
from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.gui.widgets.responsive_layout import ResponsiveFlowLayout
from yolov8.gui.widgets.yolo_support_panel import (
    create_yolo_support_panel,
    populate_yolo_support_panel,
)
from yolov8.utils.ops_feature_hub import (
    generate_multi_site_health_trend_report,
    list_multi_site_health_prediction_followups,
    list_multi_site_registry_groups,
    list_multi_site_registry_sites,
    record_multi_site_health_snapshot,
    run_multi_site_health_prediction_followups,
)
from yolov8.utils.yolo_family_adapter import build_model_profile


logger = logging.getLogger(__name__)


class _TrendLineChart(QWidget):
    """轻量趋势折线图。"""

    def __init__(self, title: str, color: str, parent=None) -> None:
        super().__init__(parent)
        self._title = title
        self._color = QColor(color)
        self._series: list[tuple[str, float]] = []
        self.setMinimumHeight(180)

    def set_series(self, series: list[tuple[str, float]]) -> None:
        self._series = [(str(label), float(value)) for label, value in series]
        self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#0F172A"))

        title_rect = QRectF(12, 10, self.width() - 24, 24)
        painter.setPen(QColor("#E5E7EB"))
        painter.drawText(title_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self._title)

        chart_rect = QRectF(14, 40, max(self.width() - 28, 10), max(self.height() - 60, 10))
        painter.setPen(QPen(QColor("#1F2937"), 1))
        painter.drawRect(chart_rect)

        if len(self._series) < 2:
            painter.setPen(QColor("#6B7280"))
            painter.drawText(chart_rect, Qt.AlignmentFlag.AlignCenter, "暂无趋势数据")
            return

        values = [value for _label, value in self._series]
        min_value = min(values)
        max_value = max(values)
        if abs(max_value - min_value) < 1e-6:
            max_value += 1.0
            min_value -= 1.0

        points: list[QPointF] = []
        step_x = chart_rect.width() / max(len(self._series) - 1, 1)
        for index, (label, value) in enumerate(self._series):
            x = chart_rect.left() + step_x * index
            ratio = (value - min_value) / max(max_value - min_value, 1e-6)
            y = chart_rect.bottom() - ratio * chart_rect.height()
            points.append(QPointF(x, y))
            if index in {0, len(self._series) - 1}:
                painter.setPen(QColor("#94A3B8"))
                text_rect = QRectF(x - 35, chart_rect.bottom() + 4, 70, 18)
                painter.drawText(text_rect, Qt.AlignmentFlag.AlignCenter, label[5:])

        painter.setPen(QPen(self._color, 2.5))
        for start, end in pairwise(points):
            painter.drawLine(start, end)
        painter.setBrush(self._color)
        painter.setPen(Qt.PenStyle.NoPen)
        for point in points:
            painter.drawEllipse(point, 3.5, 3.5)

        painter.setPen(QColor("#94A3B8"))
        painter.drawText(QRectF(chart_rect.left(), chart_rect.top() - 2, 90, 18), f"高 {max(values):.1f}")
        painter.drawText(
            QRectF(chart_rect.left(), chart_rect.bottom() - 18, 90, 18),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            f"低 {min(values):.1f}",
        )


class MultiSiteHealthTrendPage(QWidget):
    """展示近 7 天 / 30 天的多站点风险与告警走势。"""

    def __init__(self, parent=None, project_root: Path | None = None) -> None:
        super().__init__(parent)
        self._config = GUIConfigManager()
        self._project_root = Path(project_root).resolve() if project_root else None
        self._sites = []
        self._bundle = None
        self._last_followup_events = []
        self._last_open_path = ""
        self._build_ui()
        self._refresh_page()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        title_box = QVBoxLayout()
        title = QLabel("多站点健康趋势页")
        title.setObjectName("PageTitle")
        title_box.addWidget(title)
        subtitle = QLabel("不仅看当前风险，还看近 7 天 / 30 天的风险分、未闭环工单、告警总量与峰值日走势。")
        subtitle.setObjectName("MutedText")
        subtitle.setWordWrap(True)
        title_box.addWidget(subtitle)
        root.addLayout(title_box)
        header = ResponsiveFlowLayout(horizontal_spacing=8, vertical_spacing=8)

        self._group_combo = QComboBox()
        self._group_combo.currentIndexChanged.connect(self._refresh_page)
        header.addWidget(self._group_combo)

        self._site_combo = QComboBox()
        self._site_combo.currentIndexChanged.connect(self._refresh_page)
        header.addWidget(self._site_combo)

        self._period_combo = QComboBox()
        self._period_combo.addItem("近 7 天", 7)
        self._period_combo.addItem("近 30 天", 30)
        self._period_combo.currentIndexChanged.connect(self._refresh_page)
        header.addWidget(self._period_combo)

        self._capture_btn = QPushButton("记录当前快照")
        self._capture_btn.setObjectName("BtnSecondary")
        self._capture_btn.clicked.connect(self._capture_snapshot)
        header.addWidget(self._capture_btn)

        self._refresh_btn = QPushButton("刷新趋势")
        self._refresh_btn.setObjectName("BtnPrimary")
        self._refresh_btn.clicked.connect(self._refresh_page)
        header.addWidget(self._refresh_btn)

        self._followup_btn = QPushButton("执行预测联动")
        self._followup_btn.setObjectName("BtnSecondary")
        self._followup_btn.clicked.connect(self._run_prediction_followups)
        header.addWidget(self._followup_btn)

        self._open_btn = QPushButton("打开最近报告")
        self._open_btn.setObjectName("BtnSecondary")
        self._open_btn.clicked.connect(self._open_last_report)
        header.addWidget(self._open_btn)
        root.addLayout(header)

        summary_card = QFrame()
        summary_card.setObjectName("Card")
        summary_layout = QHBoxLayout(summary_card)
        summary_layout.setContentsMargins(12, 12, 12, 12)
        summary_layout.setSpacing(20)
        self._risk_lbl = QLabel("风险走势：-")
        self._risk_lbl.setObjectName("SectionTitle")
        summary_layout.addWidget(self._risk_lbl, 1)
        self._alert_lbl = QLabel("告警走势：-")
        self._alert_lbl.setObjectName("SectionTitle")
        summary_layout.addWidget(self._alert_lbl, 1)
        self._site_lbl = QLabel("站点：-")
        self._site_lbl.setObjectName("SectionTitle")
        summary_layout.addWidget(self._site_lbl, 1)
        root.addWidget(summary_card)

        chart_grid = QGridLayout()
        chart_grid.setHorizontalSpacing(10)
        chart_grid.setVerticalSpacing(10)

        risk_chart_card = QFrame()
        risk_chart_card.setObjectName("Card")
        risk_chart_layout = QVBoxLayout(risk_chart_card)
        risk_chart_layout.setContentsMargins(10, 10, 10, 10)
        self._risk_chart = _TrendLineChart("风险折线", "#00E5FF")
        risk_chart_layout.addWidget(self._risk_chart)
        chart_grid.addWidget(risk_chart_card, 0, 0)

        alert_chart_card = QFrame()
        alert_chart_card.setObjectName("Card")
        alert_chart_layout = QVBoxLayout(alert_chart_card)
        alert_chart_layout.setContentsMargins(10, 10, 10, 10)
        self._alert_chart = _TrendLineChart("告警折线", "#F59E0B")
        alert_chart_layout.addWidget(self._alert_chart)
        chart_grid.addWidget(alert_chart_card, 0, 1)

        self._ranking_table = QTableWidget(0, 4)
        self._ranking_table.setObjectName("DataTable")
        self._ranking_table.setHorizontalHeaderLabels(["站点", "分组", "风险分", "告警数"])
        self._ranking_table.verticalHeader().setVisible(False)
        self._ranking_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._ranking_table.setAlternatingRowColors(True)
        self._ranking_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        ranking_card = QFrame()
        ranking_card.setObjectName("Card")
        ranking_layout = QVBoxLayout(ranking_card)
        ranking_layout.setContentsMargins(10, 10, 10, 10)
        ranking_layout.addWidget(QLabel("Top 风险站点"))
        ranking_layout.addWidget(self._ranking_table)
        chart_grid.addWidget(ranking_card, 1, 0)

        self._calendar_table = QTableWidget(0, 7)
        self._calendar_table.setObjectName("DataTable")
        self._calendar_table.setHorizontalHeaderLabels(["一", "二", "三", "四", "五", "六", "日"])
        self._calendar_table.verticalHeader().setVisible(False)
        self._calendar_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._calendar_table.setAlternatingRowColors(True)
        self._calendar_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        calendar_card = QFrame()
        calendar_card.setObjectName("Card")
        calendar_layout = QVBoxLayout(calendar_card)
        calendar_layout.setContentsMargins(10, 10, 10, 10)
        calendar_layout.addWidget(QLabel("告警峰值日历"))
        calendar_layout.addWidget(self._calendar_table)
        chart_grid.addWidget(calendar_card, 1, 1)
        root.addLayout(chart_grid)

        self._prediction_table = QTableWidget(0, 6)
        self._prediction_table.setObjectName("DataTable")
        self._prediction_table.setHorizontalHeaderLabels(["站点", "分组", "预测风险", "风险变化", "预警", "修复建议"])
        self._prediction_table.verticalHeader().setVisible(False)
        self._prediction_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._prediction_table.setAlternatingRowColors(True)
        self._prediction_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        root.addWidget(self._prediction_table, 1)

        self._trend_table = QTableWidget(0, 8)
        self._trend_table.setObjectName("DataTable")
        self._trend_table.setHorizontalHeaderLabels(["日期", "站点", "分组", "风险分", "风险等级", "未闭环工单", "告警总量", "稳定性"])
        self._trend_table.verticalHeader().setVisible(False)
        self._trend_table.setAlternatingRowColors(True)
        self._trend_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._trend_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._trend_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._trend_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._trend_table.itemSelectionChanged.connect(self._refresh_detail_text)
        root.addWidget(self._trend_table, 1)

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
                summary_text="正在读取健康趋势链当前模型的家族与任务能力...",
            )
        )

        self._status_lbl = QLabel("等待生成多站点健康趋势报告。")
        self._status_lbl.setObjectName("MutedText")
        root.addWidget(self._status_lbl)

    def _current_group(self) -> str:
        return str(self._group_combo.currentData() or "全部站点")

    def _current_site(self) -> str:
        return str(self._site_combo.currentData() or "")

    def _set_status(self, text: str, object_name: str = "MutedText") -> None:
        self._status_lbl.setText(text)
        self._status_lbl.setStyleSheet("")
        self._status_lbl.setObjectName(object_name)
        self._status_lbl.style().unpolish(self._status_lbl)
        self._status_lbl.style().polish(self._status_lbl)

    def _set_empty_trend_view(self, message: str) -> None:
        self._sites = []
        self._bundle = None
        self._last_followup_events = []
        self._last_open_path = ""
        self._trend_table.setRowCount(0)
        self._prediction_table.setRowCount(0)
        self._ranking_table.setRowCount(0)
        self._calendar_table.setRowCount(0)
        self._risk_chart.set_series([])
        self._alert_chart.set_series([])
        self._risk_lbl.setText("风险走势：暂无数据")
        self._alert_lbl.setText("告警走势：暂无数据")
        self._site_lbl.setText("站点：-")
        self._detail_text.setPlainText(f"多站点健康趋势刷新失败：{message}")

    def _report_action_error(self, action_label: str, exc: Exception, *, reset_view: bool = False) -> None:
        logger.exception("[MultiSiteHealthTrend] %s failed", action_label)
        message = f"{action_label}失败：{exc}"
        if reset_view:
            self._set_empty_trend_view(str(exc))
        self._set_status(message, "StatusErrorLabel")
        ToastNotification.show_message(message, level="ERROR")

    def _selected_point(self):
        if self._bundle is None:
            return None
        rows = sorted({item.row() for item in self._trend_table.selectedItems()})
        if not rows:
            return self._bundle.points[0] if self._bundle.points else None
        row = rows[0]
        if 0 <= row < len(self._bundle.points):
            return self._bundle.points[row]
        return None

    def _populate_filters(self) -> None:
        selected_group = self._current_group()
        selected_site = self._current_site()
        self._sites = list_multi_site_registry_sites(project_root=self._project_root, enabled_only=True)
        groups = list_multi_site_registry_groups(project_root=self._project_root, enabled_only=True)

        self._group_combo.blockSignals(True)
        try:
            self._group_combo.clear()
            self._group_combo.addItem("全部站点", "全部站点")
            for item in groups:
                self._group_combo.addItem(item, item)
            group_index = self._group_combo.findData(selected_group)
            if group_index >= 0:
                self._group_combo.setCurrentIndex(group_index)
        finally:
            self._group_combo.blockSignals(False)

        self._site_combo.blockSignals(True)
        try:
            self._site_combo.clear()
            self._site_combo.addItem("全部站点", "")
            for item in self._sites:
                group_name = str(getattr(item, "group_name", "") or "").strip() or "未分组"
                if self._current_group() not in {"全部站点", "全部分组"} and group_name != self._current_group():
                    continue
                self._site_combo.addItem(item.site_name, item.site_id)
            site_index = self._site_combo.findData(selected_site)
            if site_index >= 0:
                self._site_combo.setCurrentIndex(site_index)
        finally:
            self._site_combo.blockSignals(False)

    def _capture_snapshot(self) -> None:
        try:
            records = record_multi_site_health_snapshot(project_root=self._project_root)
        except Exception as exc:
            self._report_action_error("记录多站点健康快照", exc)
            return
        self._refresh_page()
        ToastNotification.show_message(f"已记录多站点健康快照：{len(records)} 个站点", level="OK")

    def _execute_prediction_followups(self, *, show_toast: bool) -> int:
        try:
            events = run_multi_site_health_prediction_followups(
                project_root=self._project_root,
                site_group=self._current_group(),
                period_days=int(self._period_combo.currentData() or 7),
            )
            recent = list_multi_site_health_prediction_followups(project_root=self._project_root, limit=6)
        except Exception as exc:
            if show_toast:
                self._report_action_error("执行健康预测自动联动", exc)
            self._last_followup_events = []
            return 0
        self._last_followup_events = recent or events or []
        if show_toast:
            if events:
                ToastNotification.show_message(f"健康预测自动联动已执行：新增 {len(events)} 条", level="OK")
            else:
                ToastNotification.show_message("当前没有新增的健康预测联动项。", level="OK")
        return len(events)

    def _run_prediction_followups(self) -> None:
        created = self._execute_prediction_followups(show_toast=True)
        self._refresh_detail_text()
        self._refresh_support_panel()
        self._set_status(
            f"健康预测自动联动已执行：新增 {created} 条，当前趋势采样点 {getattr(self._bundle, 'point_count', 0)} 个。"
        )

    def _build_risk_series(self) -> list[tuple[str, float]]:
        series = list(getattr(self._bundle, "risk_trend", []) or [])
        if series:
            return [(str(label), float(value)) for label, value in series]
        grouped: dict[str, list[float]] = {}
        for item in getattr(self._bundle, "points", []) or []:
            grouped.setdefault(item.date_label, []).append(float(item.risk_score))
        return [(day, sum(values) / max(len(values), 1)) for day, values in sorted(grouped.items())]

    def _build_alert_series(self) -> list[tuple[str, float]]:
        series = list(getattr(self._bundle, "alert_trend", []) or [])
        if series:
            return [(str(label), float(value)) for label, value in series]
        grouped: dict[str, int] = {}
        for item in getattr(self._bundle, "points", []) or []:
            grouped[item.date_label] = grouped.get(item.date_label, 0) + int(item.alert_total or 0)
        return [(day, float(total)) for day, total in sorted(grouped.items())]

    def _populate_ranking(self) -> None:
        rows = list(getattr(self._bundle, "top_risk_sites", []) or [])
        if not rows:
            latest_map = {}
            for item in getattr(self._bundle, "points", []) or []:
                site_key = str(getattr(item, "site_id", "") or "").strip()
                if not site_key:
                    site_key = f"{getattr(item, 'group_name', '')}:{getattr(item, 'site_name', '')}"
                latest_map[site_key] = item
            rows = [
                {
                    "site_name": item.site_name,
                    "group_name": item.group_name,
                    "risk_score": float(item.risk_score),
                    "alert_total": int(item.alert_total or 0),
                }
                for item in latest_map.values()
            ]
            rows.sort(key=lambda row: (-float(row["risk_score"]), str(row["site_name"])))
        self._ranking_table.setRowCount(0)
        for row_index, row in enumerate(rows[:10]):
            self._ranking_table.insertRow(row_index)
            values = [
                row.get("site_name", "-"),
                row.get("group_name", "未分组"),
                f"{float(row.get('risk_score', 0.0)):.1f}",
                str(int(row.get("alert_total", 0) or 0)),
            ]
            for col, value in enumerate(values):
                self._ranking_table.setItem(row_index, col, QTableWidgetItem(str(value)))

    def _populate_calendar(self) -> None:
        entries = list(getattr(self._bundle, "alert_calendar", []) or [])
        if not entries:
            alert_map: dict[str, int] = {}
            for item in getattr(self._bundle, "points", []) or []:
                alert_map[item.date_label] = alert_map.get(item.date_label, 0) + int(item.alert_total or 0)
            entries = [{"date_label": day, "alert_total": total} for day, total in sorted(alert_map.items())]
        if not entries:
            self._calendar_table.setRowCount(0)
            return
        latest_date = max(str(item.get("date_label", "")) for item in entries)
        year = int(latest_date[:4])
        month = int(latest_date[5:7])
        alert_map = {str(item.get("date_label", "")): int(item.get("alert_total", 0) or 0) for item in entries}
        month_matrix = calendar.Calendar(firstweekday=0).monthdayscalendar(year, month)
        self._calendar_table.setRowCount(len(month_matrix))
        for row, week in enumerate(month_matrix):
            for col, day in enumerate(week):
                if day <= 0:
                    self._calendar_table.setItem(row, col, QTableWidgetItem(""))
                    continue
                key = f"{year:04d}-{month:02d}-{day:02d}"
                total = alert_map.get(key, 0)
                item = QTableWidgetItem(f"{day}\n{total}")
                if total >= 5:
                    item.setBackground(QColor("#7F1D1D"))
                elif total >= 3:
                    item.setBackground(QColor("#78350F"))
                elif total >= 1:
                    item.setBackground(QColor("#164E63"))
                self._calendar_table.setItem(row, col, item)

    def _refresh_page(self, *_args) -> None:
        try:
            self._populate_filters()
            self._bundle = generate_multi_site_health_trend_report(
                project_root=self._project_root,
                site_id=self._current_site(),
                site_group=self._current_group(),
                period_days=int(self._period_combo.currentData() or 7),
            )
        except Exception as exc:
            self._report_action_error("多站点健康趋势刷新", exc, reset_view=True)
            return
        self._last_open_path = self._bundle.markdown_path
        self._trend_table.setRowCount(0)
        for row, point in enumerate(self._bundle.points):
            self._trend_table.insertRow(row)
            values = [
                point.date_label,
                point.site_name,
                point.group_name or "未分组",
                f"{point.risk_score:.1f}",
                point.risk_level,
                str(point.open_ticket_total),
                str(point.alert_total),
                point.latest_stability_status or "-",
            ]
            for col, value in enumerate(values):
                self._trend_table.setItem(row, col, QTableWidgetItem(str(value)))
        risk_series = self._build_risk_series()
        alert_series = self._build_alert_series()
        self._risk_chart.set_series(risk_series)
        self._alert_chart.set_series(alert_series)
        self._populate_ranking()
        self._populate_calendar()
        self._populate_predictions()
        created = self._execute_prediction_followups(show_toast=False)
        self._risk_lbl.setText(f"风险走势：{risk_series[-1][1]:.1f}" if risk_series else "风险走势：暂无数据")
        self._alert_lbl.setText(f"告警走势：{int(alert_series[-1][1])}" if alert_series else "告警走势：暂无数据")
        self._site_lbl.setText(f"站点：{self._current_site() or '全部站点'}")
        self._refresh_detail_text()
        self._refresh_support_panel()
        self._set_status(
            f"多站点健康趋势已刷新：{self._bundle.point_count} 个采样点，新增自动联动 {created} 条。"
        )

    def _refresh_support_panel(self) -> None:
        model_path = self._config.get_model_path()
        profile = build_model_profile(model_path, config=self._config)
        populate_yolo_support_panel(
            getattr(self, "_support_table", None),
            getattr(self, "_support_summary_lbl", None),
            config=self._config,
            current_profile=profile,
            summary_prefix="当前健康趋势链已纳入",
        )

    def _populate_predictions(self) -> None:
        rows = list(getattr(self._bundle, "predictions", []) or [])
        self._prediction_table.setRowCount(0)
        for row_index, row in enumerate(rows[:20]):
            self._prediction_table.insertRow(row_index)
            values = [
                row.get("site_name", "-"),
                row.get("group_name", "未分组"),
                f"{float(row.get('predicted_risk_score', 0.0)):.1f}（{row.get('risk_level', '低')}）",
                f"{float(row.get('risk_delta', 0.0)):+.1f}",
                "；".join(row.get("warnings", []) or []) or "-",
                "；".join(row.get("suggestions", []) or []) or "-",
            ]
            for col, value in enumerate(values):
                self._prediction_table.setItem(row_index, col, QTableWidgetItem(str(value)))

    def _refresh_detail_text(self) -> None:
        point = self._selected_point()
        top_site = (getattr(self._bundle, "top_risk_sites", []) or [{}])[0] if self._bundle else {}
        peak_day = (getattr(self._bundle, "alert_peak_days", []) or [{}])[0] if self._bundle else {}
        lines = [
            "多站点健康趋势说明：",
            "- 趋势页会自动记录当天快照，并把历史快照按日聚合。",
            "- 风险折线适合看整体运维压力，告警折线适合看现场波动和峰值日。",
            "- Top 风险站点榜单优先展示最近一次快照里风险分最高的站点。",
            "- 预测预警会根据近 7/30 天风险、告警和稳定性变化提前提示可能掉线、告警上升或 FPS 下降的站点。",
            "",
        ]
        if point is not None:
            lines.extend(
                [
                    "当前采样点：",
                    f"- 日期：{point.date_label}",
                    f"- 站点：{point.site_name}",
                    f"- 分组：{point.group_name or '未分组'}",
                    f"- 风险分：{point.risk_score:.1f}（{point.risk_level}）",
                    f"- 未闭环工单：{point.open_ticket_total}",
                    f"- 告警总量：{point.alert_total}",
                    f"- 稳定性：{point.latest_stability_status or '-'}",
                    "",
                ]
            )
        else:
            lines.extend(["当前采样点：", "- 当前筛选下暂无趋势数据。", ""])
        if top_site:
            lines.append(
                f"- 当前 Top 风险站点：{top_site.get('site_name', '-')} / 风险 {float(top_site.get('risk_score', 0.0)):.1f}"
            )
        if peak_day:
            lines.append(f"- 当前告警峰值日：{peak_day.get('date_label', '-')} / {int(peak_day.get('alert_total', 0) or 0)} 次")
        predictions = list(getattr(self._bundle, "predictions", []) or []) if self._bundle else []
        if predictions:
            first_prediction = predictions[0]
            lines.append(
                f"- 当前预测最高风险：{first_prediction.get('site_name', '-')} / "
                f"{float(first_prediction.get('predicted_risk_score', 0.0)):.1f} / "
                f"{'；'.join(first_prediction.get('warnings', []) or [])}"
            )
        followups = list(self._last_followup_events or [])
        lines.extend(["", "最近自动联动："])
        if followups:
            for item in followups[:3]:
                site_name = item.get("site_name", "-") if isinstance(item, dict) else getattr(item, "site_name", "-")
                status = item.get("status", "-") if isinstance(item, dict) else getattr(item, "status", "-")
                task_id = item.get("inspection_task_id", "") if isinstance(item, dict) else getattr(item, "inspection_task_id", "")
                lines.append(
                    f"- {site_name}：{status} | 通知{notification_delivery_status(item)}"
                    f"{f' | 巡检任务 {task_id}' if task_id else ''}"
                )
        else:
            lines.append("- 当前暂无自动联动记录。")
        lines.extend(
            [
                "",
                "最近报告：",
                f"- 路径：{self._last_open_path or '暂无'}",
                f"- 周期：近 {int(self._period_combo.currentData() or 7)} 天",
                f"- 分组筛选：{self._current_group()}",
                f"- 站点筛选：{self._current_site() or '全部站点'}",
            ]
        )
        self._detail_text.setPlainText("\n".join(lines))

    def _open_last_report(self) -> None:
        if not self._last_open_path:
            message = "暂无可打开的趋势报告。"
            self._set_status(message, "StatusWarningLabel")
            ToastNotification.show_message(message, level="WARN")
            return
        path = Path(self._last_open_path)
        if not path.exists():
            message = "最近趋势报告不存在，请重新刷新。"
            self._set_status(message, "StatusErrorLabel")
            ToastNotification.show_message(message, level="ERROR")
            return
        if QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            ToastNotification.show_message("已打开最近趋势报告。", level="OK")
        else:
            message = "打开趋势报告失败，请检查系统权限。"
            self._set_status(message, "StatusErrorLabel")
            ToastNotification.show_message(message, level="ERROR")


__all__ = ["MultiSiteHealthTrendPage"]
