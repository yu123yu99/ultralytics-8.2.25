#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""多站点效果对比页。"""
from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.gui.widgets.yolo_support_panel import (
    create_yolo_support_panel,
    populate_yolo_support_panel,
)
from yolov8.utils.ops_feature_hub import (
    build_multi_site_effect_comparison_report,
    list_multi_site_effect_comparison_reports,
)
from yolov8.utils.yolo_family_adapter import build_model_profile


logger = logging.getLogger(__name__)


def _value(obj, key: str, default=""):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _set_table_row(table: QTableWidget, row: int, values: list[str], *, user_value: str = "") -> None:
    for col, value in enumerate(values):
        item = QTableWidgetItem(str(value))
        if col == 0 and user_value:
            item.setData(Qt.ItemDataRole.UserRole, user_value)
        table.setItem(row, col, item)


class MultiSiteEffectComparePage(QWidget):
    """对比模型发布前后、数据版本前后和现场风险变化。"""

    def __init__(self, parent=None, project_root: Path | None = None) -> None:
        super().__init__(parent)
        self._config = GUIConfigManager()
        self._project_root = Path(project_root).resolve() if project_root else None
        self._latest_report = None
        self._rows = []
        self._camera_rows = []
        self._class_rows = []
        self._model_rows = []
        self._roi_rule_rows = []
        self._navigation_context: dict = {}
        self._last_open_path = ""
        self._build_ui()
        self._refresh_page()

    def _set_status(self, text: str, object_name: str = "MutedText") -> None:
        self._status_lbl.setText(text)
        self._status_lbl.setStyleSheet("")
        self._status_lbl.setObjectName(object_name)
        self._status_lbl.style().unpolish(self._status_lbl)
        self._status_lbl.style().polish(self._status_lbl)

    def _set_empty_effect_view(self, message: str) -> None:
        self._latest_report = None
        self._rows = []
        self._camera_rows = []
        self._class_rows = []
        self._model_rows = []
        self._roi_rule_rows = []
        self._last_open_path = ""
        self._summary_lbl.setText(f"刷新效果对比失败：{message}")
        for table in (
            self._table,
            self._camera_table,
            self._class_table,
            self._model_table,
            self._roi_rule_table,
        ):
            table.setRowCount(0)
        self._detail_text.setPlainText(f"多站点效果对比刷新失败：{message}")

    def _report_action_error(self, action_label: str, exc: Exception, *, reset_view: bool = False) -> None:
        logger.exception("[MultiSiteEffectCompare] %s failed", action_label)
        message = f"{action_label}失败：{exc}"
        if reset_view:
            self._set_empty_effect_view(str(exc))
        self._set_status(message, "StatusErrorLabel")
        ToastNotification.show_message(message, level="ERROR")

    def _report_action_warning(self, message: str) -> None:
        self._set_status(message, "StatusWarningLabel")
        ToastNotification.show_message(message, level="WARN")

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("多站点效果对比页")
        title.setObjectName("PageTitle")
        title_box.addWidget(title)
        subtitle = QLabel("把站点、摄像头、类别告警、模型版本差异以及 ROI/规则影响放到一页复盘，判断上线后是否真正变好。")
        subtitle.setObjectName("MutedText")
        subtitle.setWordWrap(True)
        title_box.addWidget(subtitle)
        header.addLayout(title_box, 1)

        for text, callback, primary in (
            ("生成效果对比", self._generate_report, True),
            ("打开对比报告", self._open_report, False),
            ("刷新页面", self._refresh_page, False),
        ):
            btn = QPushButton(text)
            btn.setObjectName("BtnPrimary" if primary else "BtnSecondary")
            btn.clicked.connect(callback)
            header.addWidget(btn)
        root.addLayout(header)

        self._summary_lbl = QLabel("等待生成效果对比。")
        self._summary_lbl.setObjectName("SectionTitle")
        root.addWidget(self._summary_lbl)

        tabs = QTabWidget()
        self._table = self._make_table(["站点", "区域", "发布前风险", "发布后风险", "风险变化", "前告警", "后告警", "告警变化", "结论"])
        self._camera_table = self._make_table(["摄像头", "模型", "前告警", "后告警", "变化", "置信度", "启用", "影响"])
        self._class_table = self._make_table(["类别/规则", "前告警", "后告警", "变化"])
        self._model_table = self._make_table(["对比项", "模型/覆盖", "数据集/一致性", "FPS变化", "告警变化"])
        self._roi_rule_table = self._make_table(["摄像头", "ROI", "告警规则", "置信度", "模型", "影响"])
        tabs.addTab(self._table, "站点级")
        tabs.addTab(self._camera_table, "摄像头级")
        tabs.addTab(self._class_table, "类别告警")
        tabs.addTab(self._model_table, "模型差异")
        tabs.addTab(self._roi_rule_table, "ROI/规则影响")
        root.addWidget(tabs, 3)

        self._detail_text = QTextEdit()
        self._detail_text.setObjectName("CodeDisplay")
        self._detail_text.setReadOnly(True)
        root.addWidget(self._detail_text, 1)

        self._status_lbl = QLabel("等待生成效果对比。")
        self._status_lbl.setObjectName("MutedText")
        root.addWidget(self._status_lbl)

        root.addWidget(
            create_yolo_support_panel(
                self,
                self._refresh_support_panel,
                title="YOLO 支持矩阵",
                button_text="刷新支持矩阵",
                summary_text="正在读取效果对比当前模型的家族与任务能力...",
            )
        )

    def _make_table(self, headers: list[str]) -> QTableWidget:
        table = QTableWidget(0, len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.verticalHeader().setVisible(False)
        table.setAlternatingRowColors(True)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        table.itemSelectionChanged.connect(self._refresh_detail)
        return table

    def _selected_site_row(self):
        rows = sorted({item.row() for item in self._table.selectedItems()})
        if not rows or rows[0] >= len(self._rows):
            return None
        return self._rows[rows[0]]

    def _selected_camera_row(self):
        rows = sorted({item.row() for item in self._camera_table.selectedItems()})
        if not rows or rows[0] >= len(self._camera_rows):
            return None
        return self._camera_rows[rows[0]]

    def apply_navigation_context(self, context: dict | None) -> None:
        self._navigation_context = dict(context or {})
        if not self._apply_navigation_context() and self._navigation_context:
            self._report_action_warning("未找到深链上下文对应的站点或摄像头。")

    def _apply_navigation_context(self) -> bool:
        context = self._navigation_context
        if not context:
            return False
        target_site_id = str(context.get("site_id", "") or "")
        target_site_name = str(context.get("site_name", "") or context.get("source_label", "") or "")
        target_camera = str(context.get("camera_id", "") or context.get("camera_label", "") or "")

        for row, item in enumerate(self._rows):
            site_id = str(_value(item, "site_id", "") or "")
            site_name = str(_value(item, "site_name", "") or "")
            if (target_site_id and site_id == target_site_id) or (target_site_name and target_site_name in site_name):
                self._table.selectRow(row)
                self._set_status(f"已根据深链上下文定位到站点：{site_name or site_id}")
                self._refresh_detail()
                return True

        for row, item in enumerate(self._camera_rows):
            camera_id = str(_value(item, "camera_id", "") or "")
            camera_label = str(_value(item, "camera_label", "") or "")
            if target_camera and (target_camera == camera_id or target_camera in camera_label):
                self._camera_table.selectRow(row)
                self._set_status(f"已根据深链上下文定位到摄像头：{camera_label or camera_id}")
                self._refresh_detail()
                return True
        return False

    def _refresh_page(self) -> None:
        try:
            reports = list_multi_site_effect_comparison_reports(project_root=self._project_root, limit=10)
            self._latest_report = reports[0] if reports else None
            self._rows = list(_value(self._latest_report, "rows", []) or [])
            self._camera_rows = list(_value(self._latest_report, "camera_rows", []) or [])
            self._class_rows = list(_value(self._latest_report, "class_deltas", []) or [])
            self._model_rows = list(_value(self._latest_report, "model_diffs", []) or [])
            self._roi_rule_rows = list(_value(self._latest_report, "roi_rule_rows", []) or [])

            self._fill_site_table()
            self._fill_camera_table()
            self._fill_class_table()
            self._fill_model_table()
            self._fill_roi_rule_table()

            if self._latest_report is not None:
                self._summary_lbl.setText(
                    f"最新对比：{_value(self._latest_report, 'verdict', '-')}"
                    f" | 站点改善 {int(_value(self._latest_report, 'improved_sites', 0) or 0)} 个"
                    f" | 需关注 {int(_value(self._latest_report, 'regressed_sites', 0) or 0)} 个"
                    f" | 摄像头样本 {len(self._camera_rows)} 路"
                )
            else:
                self._summary_lbl.setText("尚未生成多站点效果对比。")
            self._refresh_support_panel()
            if not self._apply_navigation_context():
                self._refresh_detail()
        except Exception as exc:
            self._report_action_error("刷新多站点效果对比", exc, reset_view=True)

    def _refresh_support_panel(self) -> None:
        model_path = str(_value(self._latest_report, "model_path", "") or "").strip()
        if not model_path:
            model_path = self._config.get_model_path()
        profile = build_model_profile(model_path, config=self._config)
        populate_yolo_support_panel(
            getattr(self, "_support_table", None),
            getattr(self, "_support_summary_lbl", None),
            config=self._config,
            current_profile=profile,
            summary_prefix="当前效果对比链已纳入",
        )

    def _fill_site_table(self) -> None:
        self._table.setRowCount(len(self._rows))
        for row, item in enumerate(self._rows):
            _set_table_row(
                self._table,
                row,
                [
                    _value(item, "site_name", "-"),
                    _value(item, "group_name", "-"),
                    f"{float(_value(item, 'before_risk', 0.0) or 0.0):.1f}",
                    f"{float(_value(item, 'after_risk', 0.0) or 0.0):.1f}",
                    f"{float(_value(item, 'risk_delta', 0.0) or 0.0):+.1f}",
                    str(int(_value(item, "before_alerts", 0) or 0)),
                    str(int(_value(item, "after_alerts", 0) or 0)),
                    f"{int(_value(item, 'alert_delta', 0) or 0):+d}",
                    _value(item, "verdict", "-"),
                ],
                user_value=str(_value(item, "site_id", "") or ""),
            )
        if self._rows:
            self._table.selectRow(0)

    def _fill_camera_table(self) -> None:
        self._camera_table.setRowCount(len(self._camera_rows))
        for row, item in enumerate(self._camera_rows):
            _set_table_row(
                self._camera_table,
                row,
                [
                    _value(item, "camera_label", _value(item, "camera_id", "-")),
                    Path(str(_value(item, "policy_model", "") or "")).name or "-",
                    str(int(_value(item, "before_alerts", 0) or 0)),
                    str(int(_value(item, "after_alerts", 0) or 0)),
                    f"{int(_value(item, 'alert_delta', 0) or 0):+d}",
                    f"{float(_value(item, 'confidence', 0.0) or 0.0):.2f}",
                    "是" if bool(_value(item, "enabled", False)) else "否",
                    _value(item, "impact", "-"),
                ],
                user_value=str(_value(item, "camera_id", "") or ""),
            )

    def _fill_class_table(self) -> None:
        self._class_table.setRowCount(len(self._class_rows))
        for row, item in enumerate(self._class_rows):
            _set_table_row(
                self._class_table,
                row,
                [
                    _value(item, "category", "-"),
                    str(int(_value(item, "before_alerts", 0) or 0)),
                    str(int(_value(item, "after_alerts", 0) or 0)),
                    f"{int(_value(item, 'alert_delta', 0) or 0):+d}",
                ],
            )

    def _fill_model_table(self) -> None:
        self._model_table.setRowCount(len(self._model_rows))
        for row, item in enumerate(self._model_rows):
            _set_table_row(
                self._model_table,
                row,
                [
                    _value(item, "label", "-"),
                    _value(item, "model_path", "-"),
                    _value(item, "dataset_name", "-"),
                    f"{float(_value(item, 'fps_delta', 0.0) or 0.0):+.2f}",
                    f"{int(_value(item, 'alert_delta', 0) or 0):+d}",
                ],
            )

    def _fill_roi_rule_table(self) -> None:
        self._roi_rule_table.setRowCount(len(self._roi_rule_rows))
        for row, item in enumerate(self._roi_rule_rows):
            _set_table_row(
                self._roi_rule_table,
                row,
                [
                    _value(item, "camera_label", _value(item, "camera_id", "-")),
                    _value(item, "roi", "-"),
                    _value(item, "alert_rule", "-"),
                    f"{float(_value(item, 'confidence', 0.0) or 0.0):.2f}",
                    Path(str(_value(item, "model_path", "") or "")).name or "-",
                    _value(item, "impact", "-"),
                ],
                user_value=str(_value(item, "camera_id", "") or ""),
            )

    def _refresh_detail(self) -> None:
        site_row = self._selected_site_row()
        camera_row = self._selected_camera_row()
        lines = [
            "多站点效果对比说明：",
            "- 站点变化来自多站点健康快照。",
            "- 摄像头级变化会结合摄像头策略、置信度和告警变化。",
            "- 类别告警、模型差异、ROI/规则影响用于复盘为什么变好或变差。",
            "",
        ]
        if self._latest_report is not None:
            lines.extend(
                [
                    "当前报告：",
                    f"- 生成时间：{_value(self._latest_report, 'generated_at', '-')}",
                    f"- 发布模型：{Path(str(_value(self._latest_report, 'model_path', '') or '')).name or _value(self._latest_report, 'model_path', '-')}",
                    f"- 数据集版本：{_value(self._latest_report, 'dataset_name', '-')}",
                    f"- 全局 FPS：{float(_value(self._latest_report, 'before_fps', 0.0) or 0.0):.2f} -> {float(_value(self._latest_report, 'after_fps', 0.0) or 0.0):.2f}",
                    f"- 摄像头对比样本：{len(self._camera_rows)} 路",
                    f"- 类别变化样本：{len(self._class_rows)} 类",
                    f"- 总结论：{_value(self._latest_report, 'verdict', '-')}",
                    f"- Markdown：{_value(self._latest_report, 'markdown_path', '-')}",
                    f"- HTML：{_value(self._latest_report, 'html_path', '-')}",
                    f"- PDF：{_value(self._latest_report, 'pdf_path', '-')}",
                ]
            )
            suggestions = list(_value(self._latest_report, "suggestions", []) or [])
            if suggestions:
                lines.extend(["", "建议：", *[f"- {item}" for item in suggestions]])
        if site_row is not None:
            lines.extend(
                [
                    "",
                    "当前站点：",
                    f"- 站点：{_value(site_row, 'site_name', '-')}",
                    f"- 区域：{_value(site_row, 'group_name', '-')}",
                    f"- 风险：{float(_value(site_row, 'before_risk', 0.0) or 0.0):.1f} -> {float(_value(site_row, 'after_risk', 0.0) or 0.0):.1f}",
                    f"- 告警：{int(_value(site_row, 'before_alerts', 0) or 0)} -> {int(_value(site_row, 'after_alerts', 0) or 0)}",
                    f"- 结论：{_value(site_row, 'verdict', '-')}",
                ]
            )
        if camera_row is not None:
            lines.extend(
                [
                    "",
                    "当前摄像头：",
                    f"- 摄像头：{_value(camera_row, 'camera_label', _value(camera_row, 'camera_id', '-'))}",
                    f"- 策略模型：{Path(str(_value(camera_row, 'policy_model', '') or '')).name or '-'}",
                    f"- 告警变化：{int(_value(camera_row, 'before_alerts', 0) or 0)} -> {int(_value(camera_row, 'after_alerts', 0) or 0)}",
                    f"- 置信度：{float(_value(camera_row, 'confidence', 0.0) or 0.0):.2f}",
                    f"- 影响判断：{_value(camera_row, 'impact', '-')}",
                ]
            )
        self._detail_text.setPlainText("\n".join(lines))
        if not self._navigation_context:
            self._set_status("多站点效果对比已刷新。")

    def _generate_report(self) -> None:
        try:
            report = build_multi_site_effect_comparison_report(project_root=self._project_root)
        except Exception as exc:
            self._report_action_error("生成多站点效果对比", exc)
            return
        self._last_open_path = report.pdf_path or report.html_path or report.markdown_path
        self._navigation_context = {}
        self._refresh_page()
        self._set_status(f"效果对比已生成：{report.verdict}")
        ToastNotification.show_message(f"效果对比已生成：{report.verdict}", level="OK")

    def _open_report(self) -> None:
        if self._latest_report is None:
            self._report_action_warning("请先生成一份效果对比报告。")
            return
        path = Path(str(_value(self._latest_report, "pdf_path", "") or _value(self._latest_report, "html_path", "") or _value(self._latest_report, "markdown_path", "")))
        if not path.exists():
            self._set_status("效果对比报告不存在，请重新生成。", "StatusErrorLabel")
            ToastNotification.show_message("效果对比报告不存在，请重新生成。", level="ERROR")
            return
        self._last_open_path = str(path)
        if QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            self._set_status("已打开效果对比报告。")
            ToastNotification.show_message("已打开效果对比报告。", level="OK")
        else:
            self._set_status("打开报告失败，请检查系统权限。", "StatusErrorLabel")
            ToastNotification.show_message("打开报告失败，请检查系统权限。", level="ERROR")


__all__ = ["MultiSiteEffectComparePage"]
