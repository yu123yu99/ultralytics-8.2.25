#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""独立摄像头健康历史中心页面。"""
from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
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

from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.utils.ops_feature_hub import (
    build_camera_health_history_view,
    export_camera_health_history_view,
    generate_camera_health_period_report,
    list_camera_health_camera_options,
)


logger = logging.getLogger(__name__)


class CameraHealthHistoryPage(QWidget):
    """摄像头健康历史中心。"""

    def __init__(self, parent=None, project_root: Path | None = None) -> None:
        super().__init__(parent)
        self._project_root = project_root
        self._current_view: dict = {}
        self._build_ui()
        self._refresh_view()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("摄像头健康历史中心")
        title.setObjectName("PageTitle")
        title_box.addWidget(title)
        subtitle = QLabel("按日/按周查看 FPS、掉帧、断流与降级动作趋势，并支持按摄像头筛选导出。")
        subtitle.setObjectName("MutedText")
        title_box.addWidget(subtitle)
        header.addLayout(title_box, 1)

        self._refresh_btn = QPushButton("刷新历史")
        self._refresh_btn.setObjectName("BtnSecondary")
        self._refresh_btn.clicked.connect(self._refresh_view)
        header.addWidget(self._refresh_btn)

        self._generate_btn = QPushButton("生成当前周期报告")
        self._generate_btn.setObjectName("BtnSecondary")
        self._generate_btn.clicked.connect(self._on_generate_report)
        header.addWidget(self._generate_btn)

        self._export_btn = QPushButton("导出当前视图")
        self._export_btn.setObjectName("BtnPrimary")
        self._export_btn.clicked.connect(self._on_export_view)
        header.addWidget(self._export_btn)
        root.addLayout(header)

        filter_card = QFrame()
        filter_card.setObjectName("Card")
        filter_layout = QHBoxLayout(filter_card)
        filter_layout.setContentsMargins(10, 10, 10, 10)
        filter_layout.setSpacing(8)
        filter_layout.addWidget(QLabel("统计维度"))
        self._period_combo = QComboBox()
        self._period_combo.addItem("按日", userData="daily")
        self._period_combo.addItem("按周", userData="weekly")
        self._period_combo.currentIndexChanged.connect(self._refresh_view)
        filter_layout.addWidget(self._period_combo)

        filter_layout.addWidget(QLabel("摄像头"))
        self._camera_combo = QComboBox()
        self._camera_combo.addItem("全部摄像头", userData="")
        self._camera_combo.currentIndexChanged.connect(self._refresh_view)
        filter_layout.addWidget(self._camera_combo, 1)

        self._summary_lbl = QLabel("等待加载历史数据")
        self._summary_lbl.setObjectName("MutedText")
        filter_layout.addWidget(self._summary_lbl, 2)
        root.addWidget(filter_card)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        grid.addWidget(self._build_trend_card(), 0, 0)
        grid.addWidget(self._build_latest_card(), 0, 1)
        grid.setColumnStretch(0, 3)
        grid.setColumnStretch(1, 2)
        root.addLayout(grid, 1)

        detail_card = QFrame()
        detail_card.setObjectName("Card")
        detail_layout = QVBoxLayout(detail_card)
        detail_layout.setContentsMargins(10, 10, 10, 10)
        detail_layout.setSpacing(8)
        detail_title = QLabel("历史摘要")
        detail_title.setObjectName("SectionTitle")
        detail_layout.addWidget(detail_title)
        self._detail_text = QTextEdit()
        self._detail_text.setObjectName("CodeDisplay")
        self._detail_text.setReadOnly(True)
        detail_layout.addWidget(self._detail_text, 1)
        root.addWidget(detail_card, 1)

        self._status_lbl = QLabel("等待刷新摄像头健康历史")
        self._status_lbl.setObjectName("MutedText")
        root.addWidget(self._status_lbl)

    def _build_trend_card(self) -> QFrame:
        frame = QFrame()
        frame.setObjectName("Card")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)
        title = QLabel("周期趋势")
        title.setObjectName("SectionTitle")
        layout.addWidget(title)
        self._trend_table = QTableWidget(0, 8)
        self._trend_table.setObjectName("DataTable")
        self._trend_table.setHorizontalHeaderLabels(
            ["周期", "摄像头数", "样本数", "平均评分", "平均FPS", "掉帧", "断流/离线", "降级动作"]
        )
        self._trend_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._trend_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._trend_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column in range(1, 8):
            self._trend_table.horizontalHeader().setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        self._trend_table.itemSelectionChanged.connect(self._preview_current_selection)
        layout.addWidget(self._trend_table, 1)
        return frame

    def _build_latest_card(self) -> QFrame:
        frame = QFrame()
        frame.setObjectName("Card")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)
        title = QLabel("最新快照")
        title.setObjectName("SectionTitle")
        layout.addWidget(title)
        self._latest_table = QTableWidget(0, 7)
        self._latest_table.setObjectName("DataTable")
        self._latest_table.setHorizontalHeaderLabels(
            ["摄像头", "状态", "评分", "FPS", "掉帧", "降级动作", "时间"]
        )
        self._latest_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._latest_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._latest_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self._latest_table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        for column in (1, 2, 3, 4, 6):
            self._latest_table.horizontalHeader().setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        self._latest_table.itemSelectionChanged.connect(self._preview_current_selection)
        layout.addWidget(self._latest_table, 1)
        return frame

    def _refresh_camera_options(self, selected_camera: str = "") -> None:
        current = selected_camera or self._camera_combo.currentData() or ""
        self._camera_combo.blockSignals(True)
        try:
            self._camera_combo.clear()
            self._camera_combo.addItem("全部摄像头", userData="")
            for camera_id, label in list_camera_health_camera_options(project_root=self._project_root):
                self._camera_combo.addItem(label, userData=camera_id)
            index = self._camera_combo.findData(current)
            self._camera_combo.setCurrentIndex(index if index >= 0 else 0)
        finally:
            self._camera_combo.blockSignals(False)

    def _set_status(self, text: str, object_name: str = "MutedText") -> None:
        self._status_lbl.setText(text)
        self._status_lbl.setStyleSheet("")
        self._status_lbl.setObjectName(object_name)
        self._status_lbl.style().unpolish(self._status_lbl)
        self._status_lbl.style().polish(self._status_lbl)

    def _report_action_error(self, action_label: str, exc: Exception, *, notify: bool = True) -> None:
        logger.exception("[CameraHealthHistory] %s failed", action_label)
        message = f"{action_label}失败: {exc}"
        self._set_error_view(message)
        if notify:
            ToastNotification.show_message(message, level="ERROR")

    def _set_error_view(self, message: str) -> None:
        self._current_view = {
            "summary": message,
            "latest_checked_at": "",
            "bucket_rows": [],
            "latest_records": [],
            "camera_options": [],
        }
        self._summary_lbl.setText(message)
        self._populate_trend_table()
        self._populate_latest_table()
        self._preview_current_selection()
        self._set_status(message, "StatusErrorLabel")

    def _refresh_view(self) -> bool:
        try:
            selected_camera = self._camera_combo.currentData() if hasattr(self, "_camera_combo") else ""
            self._refresh_camera_options(str(selected_camera or ""))
            view = build_camera_health_history_view(
                project_root=self._project_root,
                period=self._period_combo.currentData() or "daily",
                camera_id=self._camera_combo.currentData() or "",
            )
        except Exception as exc:
            self._report_action_error("摄像头健康历史刷新", exc, notify=False)
            return False
        self._current_view = view
        self._summary_lbl.setText(view.get("summary", ""))
        self._populate_trend_table()
        self._populate_latest_table()
        self._preview_current_selection()
        self._set_status(
            f"摄像头健康历史已刷新：{view.get('latest_checked_at', '') or '暂无快照'}"
        )
        return True

    def _populate_trend_table(self) -> None:
        rows = self._current_view.get("bucket_rows", [])
        self._trend_table.setRowCount(len(rows))
        for row_index, row in enumerate(rows):
            values = [
                row.bucket_label,
                str(row.camera_count),
                str(row.sample_count),
                f"{row.average_score:.1f}",
                f"{row.average_fps:.1f}",
                str(row.drop_count),
                str(row.offline_count),
                str(row.degrade_action_count),
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if col == 0:
                    item.setData(Qt.ItemDataRole.UserRole, row.bucket_label)
                self._trend_table.setItem(row_index, col, item)

    def _populate_latest_table(self) -> None:
        rows = self._current_view.get("latest_records", [])
        self._latest_table.setRowCount(len(rows))
        for row_index, row in enumerate(rows):
            values = [
                row.camera_label,
                row.status,
                f"{row.score:.1f}",
                f"{row.fps:.1f}",
                str(row.drop_count),
                row.degrade_action,
                row.checked_at,
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if col == 0:
                    item.setData(Qt.ItemDataRole.UserRole, row.camera_id)
                self._latest_table.setItem(row_index, col, item)

    def _preview_current_selection(self) -> None:
        lines = [
            "摄像头健康历史摘要",
            "",
            self._current_view.get("summary", "暂无历史数据"),
            "",
            "趋势概览：",
        ]
        for row in self._current_view.get("bucket_rows", [])[:8]:
            lines.append(
                f"- {row.bucket_label} | 平均评分 {row.average_score:.1f} | 平均FPS {row.average_fps:.1f} | "
                f"掉帧 {row.drop_count} | 断流/离线 {row.offline_count} | 降级动作 {row.degrade_action_count}"
            )
        if not self._current_view.get("bucket_rows"):
            lines.append("- 暂无趋势记录。")
        lines.extend(["", "最新快照："])
        for row in self._current_view.get("latest_records", [])[:12]:
            lines.append(
                f"- {row.checked_at} | {row.camera_label} | 状态 {row.status} | 评分 {row.score:.1f} | "
                f"FPS {row.fps:.1f} | 降级动作 {row.degrade_action}"
            )
        if not self._current_view.get("latest_records"):
            lines.append("- 暂无快照记录。")
        self._detail_text.setPlainText("\n".join(lines))

    def _on_generate_report(self) -> None:
        period = self._period_combo.currentData() or "daily"
        try:
            report = generate_camera_health_period_report(
                project_root=self._project_root,
                period=period,
            )
        except Exception as exc:
            self._report_action_error("摄像头健康周期报告生成", exc)
            return
        refreshed = self._refresh_view()
        if not refreshed:
            return
        self._set_status(f"已生成摄像头健康{'周报' if period == 'weekly' else '日报'}：{report.markdown_path}")
        ToastNotification.show_message("摄像头健康周期报告已生成", level="OK")

    def _on_export_view(self) -> None:
        try:
            result = export_camera_health_history_view(
                project_root=self._project_root,
                period=self._period_combo.currentData() or "daily",
                camera_id=self._camera_combo.currentData() or "",
            )
            markdown_path = Path(result["markdown_path"])
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(markdown_path.parent)))
        except Exception as exc:
            self._report_action_error("摄像头健康历史导出", exc)
            return
        self._set_status(f"摄像头健康历史导出目录：{markdown_path.parent}")
        ToastNotification.show_message("摄像头健康历史已导出", level="OK")


__all__ = ["CameraHealthHistoryPage"]
