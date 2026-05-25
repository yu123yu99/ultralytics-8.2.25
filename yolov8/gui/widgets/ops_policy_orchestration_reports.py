"""Report-opening helpers for the ops policy orchestration page."""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices

from yolov8.gui.widgets.ops_policy_orchestration_details import value as _value
from yolov8.gui.widgets.toast_notification import ToastNotification


class OpsPolicyReportMixin:
    """Resolve and open policy orchestration report files."""

    def _report_attr(self, name: str, fallback):
        module = sys.modules.get(self.__class__.__module__)
        return getattr(module, name, fallback)

    def _current_report_path(self) -> str:
        active_source_map = {
            "run": self._selected_run(),
            "approval": self._selected_approval(),
            "approval_preview": self._selected_approval_preview(),
            "digest": self._selected_digest(),
            "impact": self._selected_impact(),
        }
        preferred = active_source_map.get(self._active_detail_source)
        for record in (
            preferred,
            self._selected_run(),
            self._selected_approval(),
            self._selected_approval_preview(),
            self._selected_digest(),
            self._selected_impact(),
        ):
            path = str(_value(record, "markdown_path", "") or _value(record, "report_path", "") or "")
            if path:
                return path
        return self._last_open_path


    def _open_last_report(self) -> None:
        report_path = self._current_report_path()
        if not report_path:
            ToastNotification.show_message("暂无可打开的策略编排报告。", level="WARN")
            return
        self._last_open_path = report_path
        path = Path(report_path)
        if not path.exists():
            ToastNotification.show_message("策略编排报告不存在，请重新执行。", level="WARN")
            return
        desktop_services = self._report_attr("QDesktopServices", QDesktopServices)
        q_url = self._report_attr("QUrl", QUrl)
        if desktop_services.openUrl(q_url.fromLocalFile(str(path))):
            ToastNotification.show_message("已打开策略编排报告。", level="OK")
        else:
            ToastNotification.show_message("打开报告失败，请检查系统权限。", level="WARN")


__all__ = ["OpsPolicyReportMixin"]

