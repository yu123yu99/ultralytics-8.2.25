#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Field acceptance report actions for ProjectHealthPage."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from PySide6.QtCore import QUrl

from yolov8.utils.ops_feature_hub import (
    archive_field_acceptance_report,
    build_field_acceptance_report_preview,
    export_field_acceptance_report,
    list_field_acceptance_reports,
    update_field_acceptance_report,
)


logger = logging.getLogger(__name__)


def _project_health_facade():
    module = sys.modules.get("yolov8.gui.widgets.project_health_page")
    if module is None:
        from yolov8.gui.widgets import project_health_page as module
    return module


def _project_health_callable(name: str, fallback):
    return getattr(_project_health_facade(), name, fallback)


def _export_field_acceptance_report(self) -> None:
        try:
            report = _project_health_callable('export_field_acceptance_report', export_field_acceptance_report)(project_root=self._project_root)
        except Exception as exc:
            logger.exception("现场交付验收报告导出失败")
            _project_health_facade().ToastNotification.show_message(f"现场交付验收报告导出失败: {exc}", level="ERROR")
            return
        text = self._read_markdown_report(report.markdown_path, "现场交付验收报告")
        if text is None:
            return
        self._detail_text.setPlainText(text)
        self._status_lbl.setText(f"现场交付验收报告已导出: {report.markdown_path}")
        self._refresh_acceptance_reports(select_report_id=getattr(report, "report_id", None))
        _project_health_facade().ToastNotification.show_message("现场运行一页交付验收报告已导出", level="OK")


def _refresh_acceptance_reports(self, *_, select_report_id: str | None = None) -> None:
        if not hasattr(self, "_acceptance_center_combo"):
            return
        self._acceptance_reports = _project_health_callable('list_field_acceptance_reports', list_field_acceptance_reports)(project_root=self._project_root)
        current_id = select_report_id or self._acceptance_center_combo.currentData()
        self._acceptance_center_combo.blockSignals(True)
        self._acceptance_center_combo.clear()
        for record in self._acceptance_reports:
            label = f"{record.generated_at} | {record.signature_status} | {Path(record.markdown_path).name}"
            self._acceptance_center_combo.addItem(label, userData=record.report_id)
        self._acceptance_center_combo.blockSignals(False)
        index = self._acceptance_center_combo.findData(current_id)
        if index >= 0:
            self._acceptance_center_combo.setCurrentIndex(index)
        elif self._acceptance_center_combo.count():
            self._acceptance_center_combo.setCurrentIndex(0)


def _selected_acceptance_report(self):
        report_id = self._acceptance_center_combo.currentData() if hasattr(self, "_acceptance_center_combo") else None
        for record in self._acceptance_reports:
            if record.report_id == report_id:
                return record
        return None


def _load_selected_acceptance_report(self) -> None:
        record = self._selected_acceptance_report()
        if record is None:
            _project_health_facade().ToastNotification.show_message("暂无可加载的验收报告", level="INFO")
            return
        if hasattr(self, "_acceptance_signature_combo"):
            index = self._acceptance_signature_combo.findData(record.signature_status)
            self._acceptance_signature_combo.setCurrentIndex(index if index >= 0 else 0)
        if hasattr(self, "_acceptance_signer_edit"):
            self._acceptance_signer_edit.setText(record.signed_by or "")
        if hasattr(self, "_acceptance_note_edit"):
            self._acceptance_note_edit.setText(record.note or "")
        self._detail_text.setPlainText(_project_health_callable('build_field_acceptance_report_preview', build_field_acceptance_report_preview)(record))
        self._status_lbl.setText(f"已加载验收报告：{Path(record.markdown_path).name}")


def _save_acceptance_report_meta(self) -> None:
        record = self._selected_acceptance_report()
        if record is None:
            _project_health_facade().ToastNotification.show_message("请先选择一份验收报告", level="INFO")
            return
        try:
            updated = _project_health_callable('update_field_acceptance_report', update_field_acceptance_report)(
                record.report_id,
                project_root=self._project_root,
                signature_status=self._acceptance_signature_combo.currentData() or self._acceptance_signature_combo.currentText(),
                signed_by=self._acceptance_signer_edit.text().strip(),
                note=self._acceptance_note_edit.text().strip(),
            )
        except Exception as exc:
            logger.exception("保存验收报告签字信息失败")
            _project_health_facade().ToastNotification.show_message(f"保存验收报告失败: {exc}", level="ERROR")
            return
        self._refresh_acceptance_reports(select_report_id=updated.report_id)
        self._load_selected_acceptance_report()
        _project_health_facade().ToastNotification.show_message("验收报告签字与备注已保存", level="OK")


def _export_selected_acceptance_pdf(self) -> None:
        record = self._selected_acceptance_report()
        if record is None:
            _project_health_facade().ToastNotification.show_message("请先选择一份验收报告", level="INFO")
            return
        pdf_path = Path(record.pdf_path) if record.pdf_path else None
        if not pdf_path or not pdf_path.is_file():
            _project_health_facade().ToastNotification.show_message("当前验收报告尚未生成 PDF", level="WARN")
            return
        _project_health_facade().QDesktopServices.openUrl(QUrl.fromLocalFile(str(pdf_path.parent)))
        self._status_lbl.setText(f"验收报告 PDF 所在目录：{pdf_path.parent}")
        _project_health_facade().ToastNotification.show_message("已打开验收报告 PDF 所在目录", level="OK")


def _archive_selected_acceptance_report(self) -> None:
        record = self._selected_acceptance_report()
        if record is None:
            _project_health_facade().ToastNotification.show_message("请先选择一份验收报告", level="INFO")
            return
        try:
            updated = _project_health_callable('archive_field_acceptance_report', archive_field_acceptance_report)(record.report_id, project_root=self._project_root)
        except Exception as exc:
            logger.exception("归档验收报告失败")
            _project_health_facade().ToastNotification.show_message(f"归档验收报告失败: {exc}", level="ERROR")
            return
        self._refresh_acceptance_reports(select_report_id=updated.report_id)
        self._load_selected_acceptance_report()
        _project_health_facade().ToastNotification.show_message("验收报告已归档", level="OK")


_ACCEPTANCE_METHODS = ('_export_field_acceptance_report', '_refresh_acceptance_reports', '_selected_acceptance_report', '_load_selected_acceptance_report', '_save_acceptance_report_meta', '_export_selected_acceptance_pdf', '_archive_selected_acceptance_report')


def install_project_health_page_acceptance_actions(page_cls) -> None:
    for name in _ACCEPTANCE_METHODS:
        setattr(page_cls, name, globals()[name])
