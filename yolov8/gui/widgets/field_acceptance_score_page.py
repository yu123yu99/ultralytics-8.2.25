#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""交付验收自动化评分页。"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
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

from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.utils.ops_feature_hub import (
    archive_field_acceptance_score_report,
    export_field_acceptance_score_bundle,
    generate_field_acceptance_score_report,
    list_field_acceptance_score_reports,
)


def _attr(obj, name: str, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


class _ScoreCard(QFrame):
    def __init__(self, title: str, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(6)
        label = QLabel(title)
        label.setObjectName("MutedText")
        layout.addWidget(label)
        self.value_label = QLabel("--")
        self.value_label.setObjectName("MetricValue")
        layout.addWidget(self.value_label)
        self.detail_label = QLabel("")
        self.detail_label.setObjectName("MutedText")
        self.detail_label.setWordWrap(True)
        layout.addWidget(self.detail_label)

    def set_value(self, value: str, detail: str = "") -> None:
        self.value_label.setText(value)
        self.detail_label.setText(detail)


class FieldAcceptanceScorePage(QWidget):
    """一键整合健康、模型、排程、SLA 与备份状态，生成交付验收评分。"""

    def __init__(self, parent=None, project_root: Path | None = None) -> None:
        super().__init__(parent)
        self._project_root = Path(project_root).resolve() if project_root else None
        self._report = None
        self._reports = []
        self._last_open_path = ""
        self._build_ui()
        self._refresh_history()
        self._load_latest_report()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("交付验收自动化评分")
        title.setObjectName("PageTitle")
        title_box.addWidget(title)
        subtitle = QLabel("一键整合健康检查、模型版本、排程状态、SLA 状态和备份状态，生成中文评分、历史台账与归档留存。")
        subtitle.setObjectName("MutedText")
        subtitle.setWordWrap(True)
        title_box.addWidget(subtitle)
        header.addLayout(title_box, 1)

        self._generate_btn = QPushButton("生成验收评分")
        self._generate_btn.setObjectName("BtnPrimary")
        self._generate_btn.clicked.connect(self._generate_report)
        header.addWidget(self._generate_btn)

        self._refresh_btn = QPushButton("刷新历史台账")
        self._refresh_btn.setObjectName("BtnSecondary")
        self._refresh_btn.clicked.connect(self._refresh_history)
        header.addWidget(self._refresh_btn)

        self._archive_btn = QPushButton("归档当前评分")
        self._archive_btn.setObjectName("BtnSecondary")
        self._archive_btn.clicked.connect(self._archive_current_report)
        header.addWidget(self._archive_btn)

        self._export_btn = QPushButton("导出历史台账")
        self._export_btn.setObjectName("BtnSecondary")
        self._export_btn.clicked.connect(self._export_history_bundle)
        header.addWidget(self._export_btn)

        self._open_btn = QPushButton("打开当前报告")
        self._open_btn.setObjectName("BtnSecondary")
        self._open_btn.clicked.connect(self._open_report)
        header.addWidget(self._open_btn)
        root.addLayout(header)

        cards = QGridLayout()
        cards.setHorizontalSpacing(10)
        cards.setVerticalSpacing(10)
        self._score_card = _ScoreCard("验收评分")
        self._health_card = _ScoreCard("健康检查")
        self._schedule_card = _ScoreCard("排程状态")
        self._sla_card = _ScoreCard("SLA 状态")
        cards.addWidget(self._score_card, 0, 0)
        cards.addWidget(self._health_card, 0, 1)
        cards.addWidget(self._schedule_card, 0, 2)
        cards.addWidget(self._sla_card, 0, 3)
        root.addLayout(cards)

        self._compare_lbl = QLabel("趋势对比：等待生成验收评分。")
        self._compare_lbl.setObjectName("SectionTitle")
        root.addWidget(self._compare_lbl)

        self._check_table = QTableWidget(0, 5)
        self._check_table.setObjectName("DataTable")
        self._check_table.setHorizontalHeaderLabels(["检查项", "状态", "扣分", "说明", "建议"])
        self._check_table.verticalHeader().setVisible(False)
        self._check_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._check_table.setAlternatingRowColors(True)
        self._check_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        root.addWidget(self._check_table, 1)

        history_title = QLabel("验收评分历史中心")
        history_title.setObjectName("SectionTitle")
        root.addWidget(history_title)

        self._history_table = QTableWidget(0, 7)
        self._history_table.setObjectName("DataTable")
        self._history_table.setHorizontalHeaderLabels(["生成时间", "评分", "评级", "健康", "排程", "SLA", "归档"])
        self._history_table.verticalHeader().setVisible(False)
        self._history_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._history_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._history_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._history_table.setAlternatingRowColors(True)
        self._history_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._history_table.itemSelectionChanged.connect(self._load_selected_history)
        root.addWidget(self._history_table, 1)

        self._detail_text = QTextEdit()
        self._detail_text.setObjectName("CodeDisplay")
        self._detail_text.setReadOnly(True)
        root.addWidget(self._detail_text, 1)

        self._status_lbl = QLabel("等待生成交付验收评分。")
        self._status_lbl.setObjectName("MutedText")
        root.addWidget(self._status_lbl)

    def _history_ids(self) -> list[str]:
        return [str(_attr(item, "report_id", "")) for item in self._reports if str(_attr(item, "report_id", "")).strip()]

    def _build_compare_text(self) -> str:
        if not self._reports:
            return "趋势对比：暂无历史评分。"
        scores = [float(_attr(item, "score", 0.0) or 0.0) for item in self._reports[:5]]
        avg_score = sum(scores) / max(len(scores), 1)
        latest = self._reports[0]
        if len(self._reports) >= 2:
            delta = float(_attr(self._reports[0], "score", 0.0) or 0.0) - float(_attr(self._reports[1], "score", 0.0) or 0.0)
            delta_text = f"{delta:+.2f}"
        else:
            delta_text = "首次记录"
        return (
            f"趋势对比：最近 {min(len(self._reports), 5)} 次平均 {avg_score:.2f}，"
            f"当前 {float(_attr(latest, 'score', 0.0) or 0.0):.2f}，较上次 {delta_text}。"
        )

    def _selected_history_report(self):
        rows = sorted({item.row() for item in self._history_table.selectedItems()})
        if not rows:
            return self._report
        item = self._history_table.item(rows[0], 0)
        report_id = str(item.data(Qt.ItemDataRole.UserRole) or "") if item else ""
        for record in self._reports:
            if str(_attr(record, "report_id", "")) == report_id:
                return record
        return self._report

    def _select_history_row(self, report_id: str) -> None:
        self._history_table.blockSignals(True)
        self._history_table.clearSelection()
        for row in range(self._history_table.rowCount()):
            item = self._history_table.item(row, 0)
            if item and str(item.data(Qt.ItemDataRole.UserRole) or "") == str(report_id or ""):
                self._history_table.selectRow(row)
                break
        self._history_table.blockSignals(False)

    def _refresh_history(self, *, select_report_id: str = "") -> None:
        self._reports = list_field_acceptance_score_reports(project_root=self._project_root, limit=200)
        self._history_table.setRowCount(0)
        for row, report in enumerate(self._reports):
            self._history_table.insertRow(row)
            values = [
                _attr(report, "generated_at", "-"),
                f"{float(_attr(report, 'score', 0.0) or 0.0):.2f}",
                _attr(report, "grade", "-"),
                _attr(report, "health_status", "-"),
                _attr(report, "schedule_status", "-"),
                _attr(report, "sla_status", "-"),
                "已归档" if bool(_attr(report, "archived", False)) else "未归档",
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                if col == 0:
                    item.setData(Qt.ItemDataRole.UserRole, str(_attr(report, "report_id", "")))
                self._history_table.setItem(row, col, item)
        self._compare_lbl.setText(self._build_compare_text())
        target_id = select_report_id or str(_attr(self._report, "report_id", "") or "")
        if not target_id and self._reports:
            target_id = str(_attr(self._reports[0], "report_id", ""))
        if target_id:
            self._select_history_row(target_id)

    def _load_latest_report(self) -> None:
        if self._reports:
            self._apply_report(self._reports[0], show_toast=False)
            self._select_history_row(str(_attr(self._reports[0], "report_id", "")))

    def _load_selected_history(self) -> None:
        report = self._selected_history_report()
        if report is not None:
            self._apply_report(report, show_toast=False)

    def _generate_report(self) -> None:
        try:
            report = generate_field_acceptance_score_report(project_root=self._project_root)
        except Exception as exc:
            ToastNotification.show_message(f"生成验收评分失败：{exc}", level="WARN")
            self._status_lbl.setText(f"生成验收评分失败：{exc}")
            return
        self._refresh_history(select_report_id=str(_attr(report, "report_id", "")))
        self._apply_report(report)

    def _apply_report(self, report, *, show_toast: bool = True) -> None:
        self._report = report
        preferred_path = str(_attr(report, "html_path", "") or _attr(report, "markdown_path", "") or "")
        self._last_open_path = preferred_path
        self._score_card.set_value(f"{float(_attr(report, 'score', 0.0) or 0.0):.1f}", f"评级：{_attr(report, 'grade', '待评估')}")
        self._health_card.set_value(str(_attr(report, "health_status", "-")), f"模型：{_attr(report, 'model_status', '-')}")
        self._schedule_card.set_value(str(_attr(report, "schedule_status", "-")), f"备份：{_attr(report, 'backup_status', '-')}")
        self._sla_card.set_value(str(_attr(report, "sla_status", "-")), f"建议 {len(_attr(report, 'suggestions', []) or [])} 条")

        self._check_table.setRowCount(0)
        for row, item in enumerate(list(_attr(report, "checks", []) or [])):
            self._check_table.insertRow(row)
            values = [
                _attr(item, "name", item.get("name", "-") if isinstance(item, dict) else "-"),
                _attr(item, "status", item.get("status", "-") if isinstance(item, dict) else "-"),
                f"{abs(float(_attr(item, 'score_delta', item.get('score_delta', 0.0) if isinstance(item, dict) else 0.0) or 0.0)):.1f}",
                _attr(item, "detail", item.get("detail", "-") if isinstance(item, dict) else "-"),
                _attr(item, "suggestion", item.get("suggestion", "-") if isinstance(item, dict) else "-"),
            ]
            for col, value in enumerate(values):
                self._check_table.setItem(row, col, QTableWidgetItem(str(value)))

        lines = [
            "交付验收评分说明：",
            "- 分数由健康状态、模型资产、排程队列、SLA 闭环和备份状态共同计算。",
            "- 历史台账会保留每次评分结果，可用于趋势对比、归档与现场交付留存。",
            "",
            f"- 报告编号：{_attr(report, 'report_id', '-')}",
            f"- 生成时间：{_attr(report, 'generated_at', '-')}",
            f"- 当前评分：{float(_attr(report, 'score', 0.0) or 0.0):.2f} / {_attr(report, 'grade', '-')}",
            f"- 归档状态：{'已归档' if bool(_attr(report, 'archived', False)) else '未归档'}",
            f"- Markdown：{_attr(report, 'markdown_path', '-')}",
            f"- HTML：{_attr(report, 'html_path', '-')}",
            f"- PDF：{_attr(report, 'pdf_path', '-')}",
            "",
            self._build_compare_text(),
            "",
            "整改建议：",
            *[f"- {item}" for item in list(_attr(report, "suggestions", []) or [])],
        ]
        self._detail_text.setPlainText("\n".join(lines))
        self._status_lbl.setText(f"验收评分已加载：{float(_attr(report, 'score', 0.0) or 0.0):.1f} / {_attr(report, 'grade', '-')}")
        self._archive_btn.setEnabled(self._report is not None and not bool(_attr(report, "archived", False)))
        if show_toast:
            ToastNotification.show_message(
                f"验收评分已生成：{float(_attr(report, 'score', 0.0) or 0.0):.1f} / {_attr(report, 'grade', '-')}",
                level="OK",
            )

    def _archive_current_report(self) -> None:
        if self._report is None:
            ToastNotification.show_message("当前没有可归档的验收评分。", level="WARN")
            return
        try:
            report = archive_field_acceptance_score_report(
                str(_attr(self._report, "report_id", "")),
                project_root=self._project_root,
            )
        except Exception as exc:
            ToastNotification.show_message(f"归档验收评分失败：{exc}", level="WARN")
            return
        self._refresh_history(select_report_id=str(_attr(report, "report_id", "")))
        self._apply_report(report, show_toast=False)
        self._status_lbl.setText(f"验收评分已归档：{_attr(report, 'report_id', '-')}")
        ToastNotification.show_message("验收评分已归档。", level="OK")

    def _export_history_bundle(self) -> None:
        report_ids = []
        rows = sorted({item.row() for item in self._history_table.selectedItems()})
        for row in rows:
            item = self._history_table.item(row, 0)
            if item:
                report_ids.append(str(item.data(Qt.ItemDataRole.UserRole) or ""))
        if not report_ids:
            report_ids = self._history_ids()[:20]
        if not report_ids:
            ToastNotification.show_message("当前没有可导出的验收评分历史。", level="WARN")
            return
        try:
            bundle = export_field_acceptance_score_bundle(report_ids, project_root=self._project_root)
        except Exception as exc:
            ToastNotification.show_message(f"导出验收评分历史失败：{exc}", level="WARN")
            return
        self._last_open_path = str(_attr(bundle, "html_path", "") or _attr(bundle, "manifest_path", "") or "")
        self._status_lbl.setText(f"验收评分历史台账已导出：{_attr(bundle, 'bundle_dir', '-')}")
        ToastNotification.show_message(
            f"验收评分历史台账已导出：{_attr(bundle, 'report_count', 0)} 条",
            level="OK",
        )

    def _open_report(self) -> None:
        if not self._last_open_path:
            ToastNotification.show_message("暂无可打开的验收评分报告。", level="WARN")
            return
        path = Path(self._last_open_path)
        if not path.exists():
            ToastNotification.show_message("验收评分报告不存在，请重新生成或重新导出。", level="WARN")
            return
        if QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            ToastNotification.show_message("已打开验收评分报告。", level="OK")
        else:
            ToastNotification.show_message("打开验收评分报告失败，请检查系统权限。", level="WARN")


__all__ = ["FieldAcceptanceScorePage"]
