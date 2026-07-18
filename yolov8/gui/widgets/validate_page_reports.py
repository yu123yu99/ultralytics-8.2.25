#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validation report-center workflow for ValidatePage."""
from __future__ import annotations

import logging

from yolov8.gui.widgets.validate_page_common import (
    QDesktopServices,
    QUrl,
    Qt,
    Path,
    ToastNotification,
    _page_attr,
)


logger = logging.getLogger(__name__)


class ValidatePageReportsMixin:
    """Validation report-center workflow for ValidatePage."""

    def _set_report_status(self, text: str, object_name: str = "MutedText") -> None:
        label = getattr(self, "_report_status_lbl", None)
        if label is None:
            return
        label.setText(text)
        label.setStyleSheet("")
        label.setObjectName(object_name)
        label.style().unpolish(label)
        label.style().polish(label)

    def _set_empty_report_center(self, message: str) -> None:
        self._report_records = []
        self._filtered_report_records = []
        self._report_record_lookup = {}
        report_list = getattr(self, "_report_list", None)
        report_preview = getattr(self, "_report_preview", None)
        if report_list is not None:
            report_list.clear()
        if report_preview is not None:
            report_preview.setPlainText(f"验证报告中心刷新失败：{message}")
        if hasattr(self, "_report_count_lbl"):
            self._report_count_lbl.setText("已筛选 0 / 共 0 条")
        if hasattr(self, "_report_export_digest_btn"):
            self._report_export_digest_btn.setEnabled(False)
        self._set_report_actions_enabled(False, record=None)

    def _report_action_error(self, action_label: str, exc: Exception, *, reset_view: bool = False) -> None:
        logger.exception("[ValidateReportCenter] %s failed", action_label)
        message = f"{action_label}失败：{exc}"
        if reset_view:
            self._set_empty_report_center(str(exc))
        self._set_report_status(message, "StatusErrorLabel")
        ToastNotification.show_message(message, level="ERROR")

    def _report_action_warning(self, message: str) -> None:
        self._set_report_status(message, "StatusWarningLabel")
        ToastNotification.show_message(message, level="WARN")

    def _ensure_report_center_dialog(self):
        if self._report_center_dialog is None:
            self._report_center_dialog = self._create_report_center_dialog()
        return self._report_center_dialog

    def _report_record_key(self, record) -> str:
        json_path = str(getattr(record, "json_path", "") or "")
        if json_path:
            return json_path
        return f"{getattr(record, 'generated_at', '')}|{getattr(record, 'model_path', '')}"

    def _selected_report_record(self):
        report_list = getattr(self, "_report_list", None)
        if report_list is None:
            return None
        item = report_list.currentItem()
        if item is None:
            return None
        key = item.data(Qt.ItemDataRole.UserRole)
        return self._report_record_lookup.get(key)

    def _set_report_actions_enabled(self, enabled: bool, *, record=None) -> None:
        record = record or self._selected_report_record()
        for widget_name, attr_name in (
            ("_report_open_md_btn", "markdown_path"),
            ("_report_open_html_btn", "html_path"),
            ("_report_open_pdf_btn", "pdf_path"),
        ):
            widget = getattr(self, widget_name, None)
            if widget is None:
                continue
            if not enabled or record is None:
                widget.setEnabled(False)
                continue
            widget.setEnabled(Path(str(getattr(record, attr_name, "") or "")).is_file())

    def _report_filter_keyword(self) -> str:
        widget = getattr(self, "_report_filter_edit", None)
        return widget.text().strip().lower() if widget is not None else ""

    def _get_filtered_report_records(self) -> list:
        keyword = self._report_filter_keyword()
        if not keyword:
            return list(self._report_records)
        filtered = []
        for record in self._report_records:
            haystack = "\n".join(
                [
                    str(getattr(record, "generated_at", "") or ""),
                    str(getattr(record, "model_path", "") or ""),
                    str(getattr(record, "dataset_path", "") or ""),
                    str(getattr(record, "title", "") or ""),
                ]
            ).lower()
            if keyword in haystack:
                filtered.append(record)
        return filtered

    def _on_report_filter_changed(self) -> None:
        if getattr(self, "_report_list", None) is None:
            return
        self._refresh_report_center()

    def _export_filtered_report_digest(self) -> None:
        records = list(self._filtered_report_records)
        if not records:
            self._report_action_warning("当前筛选结果为空，无法导出摘要")
            return
        try:
            path = Path(_page_attr("export_validation_report_digest")(records))
            opened = QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.resolve())))
        except Exception as exc:
            self._report_action_error("导出验证报告筛选摘要", exc)
            return
        if opened:
            self._set_report_status(f"已导出并打开验证报告筛选摘要：{path}")
            ToastNotification.show_message("已导出并打开验证报告筛选摘要", level="OK")
        else:
            message = f"打开验证报告筛选摘要失败，请检查系统权限：{path}"
            self._set_report_status(message, "StatusErrorLabel")
            ToastNotification.show_message(message, level="ERROR")

    def _refresh_report_center(
        self,
        *,
        preferred_key: str = "",
        show_toast: bool = False,
    ) -> bool:
        report_list = getattr(self, "_report_list", None)
        report_preview = getattr(self, "_report_preview", None)
        if report_list is None or report_preview is None:
            return False

        try:
            current_record = self._selected_report_record()
            selected_key = preferred_key or (
                self._report_record_key(current_record) if current_record is not None else ""
            )
            self._report_records = _page_attr("list_validation_report_records")(limit=80)
            self._filtered_report_records = self._get_filtered_report_records()
            self._report_record_lookup = {
                self._report_record_key(record): record
                for record in self._filtered_report_records
            }
            if hasattr(self, "_report_count_lbl"):
                self._report_count_lbl.setText(
                    f"已筛选 {len(self._filtered_report_records)} / 共 {len(self._report_records)} 条"
                )
            if hasattr(self, "_report_export_digest_btn"):
                self._report_export_digest_btn.setEnabled(bool(self._filtered_report_records))
        except Exception as exc:
            self._report_action_error("刷新验证报告中心", exc, reset_view=True)
            return False

        try:
            report_list.blockSignals(True)
            report_list.clear()
            selected_row = -1
            for row, record in enumerate(self._filtered_report_records):
                key = self._report_record_key(record)
                report_list.addItem(
                    f"{record.generated_at} | {Path(record.model_path).name or '未命名模型'}"
                )
                item = report_list.item(row)
                item.setData(Qt.ItemDataRole.UserRole, key)
                item.setToolTip(
                    "\n".join(
                        [
                            f"模型：{record.model_path or '-'}",
                            f"数据集：{record.dataset_path or '-'}",
                        ]
                    )
                )
                if key == selected_key:
                    selected_row = row
            if self._filtered_report_records:
                if selected_row < 0:
                    selected_row = 0
                report_list.setCurrentRow(selected_row)
        except Exception as exc:
            self._report_action_error("刷新验证报告中心", exc, reset_view=True)
            return False
        finally:
            report_list.blockSignals(False)

        if self._filtered_report_records:
            if not self._on_report_selection_changed():
                return False
            if show_toast:
                ToastNotification.show_message(
                    f"验证报告中心已刷新，当前显示 {len(self._filtered_report_records)} / {len(self._report_records)} 条记录",
                    level="OK",
                )
            self._set_report_status(
                f"验证报告中心已刷新：{len(self._filtered_report_records)} / {len(self._report_records)} 条记录"
            )
            return True

        report_preview.setPlainText("暂无验证报告。\n\n完成一次模型验证后，这里会自动显示中文报告预览与导出入口。")
        if self._report_records and not self._filtered_report_records:
            report_preview.setPlainText("当前筛选条件下没有匹配的验证报告，请修改筛选关键词后重试。")
            self._set_report_actions_enabled(False, record=None)
            self._set_report_status("当前筛选条件下没有匹配的验证报告", "StatusWarningLabel")
            if show_toast:
                ToastNotification.show_message("当前筛选条件下没有匹配的验证报告", level="INFO")
            return True

        self._set_report_actions_enabled(False, record=None)
        self._set_report_status("验证报告中心暂无记录", "StatusWarningLabel")
        if show_toast:
            ToastNotification.show_message("验证报告中心暂无记录", level="INFO")
        return True

    def _on_report_selection_changed(self) -> bool:
        report_preview = getattr(self, "_report_preview", None)
        if report_preview is None:
            return False
        record = self._selected_report_record()
        if record is None:
            report_preview.setPlainText("请选择左侧的一条验证报告记录。")
            self._set_report_actions_enabled(False, record=None)
            return False
        try:
            preview = _page_attr("build_validation_report_preview")(record)
        except Exception as exc:
            report_preview.setPlainText(f"加载验证报告预览失败：{exc}")
            self._set_report_actions_enabled(False, record=None)
            self._report_action_error("加载验证报告预览", exc)
            return False
        report_preview.setPlainText(preview)
        self._set_report_actions_enabled(True, record=record)
        self._set_report_status(f"已加载验证报告：{Path(str(getattr(record, 'json_path', '') or '')).name or '-'}")
        return True

    def _open_selected_report(self, attr_name: str, label: str) -> None:
        record = self._selected_report_record()
        if record is None:
            self._report_action_warning("请先选择一条验证报告记录")
            return
        try:
            path = Path(str(getattr(record, attr_name, "") or ""))
            if not path.is_file():
                message = f"{label} 文件暂未生成"
                self._set_report_status(message, "StatusErrorLabel")
                ToastNotification.show_message(message, level="ERROR")
                return
            opened = QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.resolve())))
        except Exception as exc:
            self._report_action_error(f"打开验证报告{label}文件", exc)
            return
        if opened:
            self._set_report_status(f"已打开验证报告{label}文件：{path}")
            ToastNotification.show_message(f"已打开验证报告{label}文件", level="OK")
        else:
            message = f"打开验证报告{label}文件失败，请检查系统权限：{path}"
            self._set_report_status(message, "StatusErrorLabel")
            ToastNotification.show_message(message, level="ERROR")

    def _open_report_directory(self) -> None:
        try:
            report_dir = getattr(self._last_report_bundle, "output_dir", "") if self._last_report_bundle else ""
            path = Path(report_dir) if report_dir else Path(_page_attr("resolve_validation_report_dir")())
            path.mkdir(parents=True, exist_ok=True)
            opened = QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.resolve())))
        except Exception as exc:
            self._report_action_error("打开验证报告目录", exc)
            return
        if opened:
            self._set_report_status(f"已打开验证报告目录：{path}")
            ToastNotification.show_message("已打开验证报告目录", level="OK")
        else:
            message = f"打开验证报告目录失败，请检查系统权限：{path}"
            self._set_report_status(message, "StatusErrorLabel")
            ToastNotification.show_message(message, level="ERROR")

    def _on_open_report_center(self) -> None:
        try:
            dialog = self._ensure_report_center_dialog()
            refreshed = self._refresh_report_center(
                preferred_key=str(getattr(self._last_report_bundle, "json_path", "") or ""),
            )
            dialog.show()
            dialog.raise_()
            dialog.activateWindow()
        except Exception as exc:
            self._report_action_error("打开验证报告中心", exc)
            return
        if refreshed:
            ToastNotification.show_message("已打开验证报告中心", level="OK")


__all__ = ["ValidatePageReportsMixin"]
