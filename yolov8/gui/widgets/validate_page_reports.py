#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validation report-center workflow for ValidatePage."""
from __future__ import annotations

from yolov8.gui.widgets.validate_page_common import *  # noqa: F401,F403


class ValidatePageReportsMixin:
    """Validation report-center workflow for ValidatePage."""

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
            ToastNotification.show_message("当前筛选结果为空，无法导出摘要", level="INFO")
            return
        path = _page_attr("export_validation_report_digest")(records)
        if QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.resolve()))):
            ToastNotification.show_message("已导出并打开验证报告筛选摘要", level="OK")
        else:
            ToastNotification.show_message(f"筛选摘要文件：{path}", level="INFO")

    def _refresh_report_center(
        self,
        *,
        preferred_key: str = "",
        show_toast: bool = False,
    ) -> None:
        report_list = getattr(self, "_report_list", None)
        report_preview = getattr(self, "_report_preview", None)
        if report_list is None or report_preview is None:
            return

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
        report_list.blockSignals(False)

        if self._filtered_report_records:
            if selected_row < 0:
                selected_row = 0
            report_list.setCurrentRow(selected_row)
            self._on_report_selection_changed()
            if show_toast:
                ToastNotification.show_message(
                    f"验证报告中心已刷新，当前显示 {len(self._filtered_report_records)} / {len(self._report_records)} 条记录",
                    level="OK",
                )
            return

        report_preview.setPlainText("暂无验证报告。\n\n完成一次模型验证后，这里会自动显示中文报告预览与导出入口。")
        if self._report_records and not self._filtered_report_records:
            report_preview.setPlainText("当前筛选条件下没有匹配的验证报告，请修改筛选关键词后重试。")
            self._set_report_actions_enabled(False, record=None)
            if show_toast:
                ToastNotification.show_message("当前筛选条件下没有匹配的验证报告", level="INFO")
            return

        self._set_report_actions_enabled(False, record=None)
        if show_toast:
            ToastNotification.show_message("验证报告中心暂无记录", level="INFO")

    def _on_report_selection_changed(self) -> None:
        report_preview = getattr(self, "_report_preview", None)
        if report_preview is None:
            return
        record = self._selected_report_record()
        if record is None:
            report_preview.setPlainText("请选择左侧的一条验证报告记录。")
            self._set_report_actions_enabled(False, record=None)
            return
        report_preview.setPlainText(_page_attr("build_validation_report_preview")(record))
        self._set_report_actions_enabled(True, record=record)

    def _open_selected_report(self, attr_name: str, label: str) -> None:
        record = self._selected_report_record()
        if record is None:
            ToastNotification.show_message("请先选择一条验证报告记录", level="INFO")
            return
        path = Path(str(getattr(record, attr_name, "") or ""))
        if not path.is_file():
            ToastNotification.show_message(f"{label} 文件暂未生成", level="WARN")
            return
        if QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.resolve()))):
            ToastNotification.show_message(f"已打开验证报告{label}文件", level="OK")
        else:
            ToastNotification.show_message(f"{label} 文件路径：{path}", level="INFO")

    def _open_report_directory(self) -> None:
        report_dir = getattr(self._last_report_bundle, "output_dir", "") if self._last_report_bundle else ""
        path = Path(report_dir) if report_dir else _page_attr("resolve_validation_report_dir")()
        path.mkdir(parents=True, exist_ok=True)
        if QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.resolve()))):
            ToastNotification.show_message("已打开验证报告目录", level="OK")
        else:
            ToastNotification.show_message(f"验证报告目录：{path}", level="INFO")

    def _on_open_report_center(self) -> None:
        dialog = self._ensure_report_center_dialog()
        self._refresh_report_center(
            preferred_key=str(getattr(self._last_report_bundle, "json_path", "") or ""),
        )
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        ToastNotification.show_message("已打开验证报告中心", level="OK")


__all__ = ["ValidatePageReportsMixin"]
