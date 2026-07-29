#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""安全中心页面，运行逻辑与 UI 装配分离。"""
from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QTableWidgetItem, QWidget

from yolov8.gui.widgets.security_hub_page_helpers import _ScanThread
from yolov8.gui.widgets.security_hub_page_sections import (
    install_security_hub_page_sections,
)
from yolov8.gui.widgets.operation_status import (
    STATUS_ERROR,
    STATUS_RUNNING,
    STATUS_SUCCESS,
    set_status_label,
)
from yolov8.gui.widgets.toast_notification import ToastNotification


class SecurityHubPage(QWidget):
    """安全审计、逻辑扫描与摘要报告页面。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._scan_thread: Optional[_ScanThread] = None
        self._build_ui()

    def _on_refresh_audit(self) -> None:
        try:
            from yolov8.core.security.audit_engine import AuditEngine

            engine = AuditEngine()
            history = engine.get_history(limit=200)
            self._audit_table.setRowCount(0)
            for entry in history:
                row = self._audit_table.rowCount()
                self._audit_table.insertRow(row)
                values = [
                    str(entry.get("ts", ""))[:19],
                    str(entry.get("topic", "")),
                    str(entry.get("user", "")),
                    str(entry.get("action", "")),
                    self._display_result(entry.get("result", "")),
                    str(entry.get("msg", "")),
                ]
                for col, value in enumerate(values):
                    item = QTableWidgetItem(value)
                    raw_result = str(entry.get("result", "")).lower()
                    if col == 4 and raw_result in ("error", "fail", "blocked"):
                        item.setForeground(Qt.GlobalColor.red)
                    elif col == 4 and raw_result in ("ok", "success", "allowed"):
                        item.setForeground(Qt.GlobalColor.green)
                    self._audit_table.setItem(row, col, item)

            count = len(history)
            self._audit_count_lbl.setText(f"总计: {count} 条")
            ToastNotification.show_message(
                f"已加载 {count} 条审计记录",
                level="INFO",
            )
        except Exception as exc:
            ToastNotification.show_message(
                f"加载审计历史失败: {exc}",
                level="ERROR",
            )

    def _on_export_audit_csv(self) -> None:
        if self._audit_table.rowCount() == 0:
            ToastNotification.show_message("暂无可导出的审计数据", level="WARN")
            return

        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "导出审计历史",
            "audit_history.csv",
            "CSV 文件 (*.csv)",
        )
        if not save_path:
            return

        try:
            import csv

            with open(save_path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(
                    ["时间", "主题", "用户", "动作", "结果", "消息"]
                )
                for row in range(self._audit_table.rowCount()):
                    writer.writerow(
                        [self._audit_table.item(row, col).text() for col in range(6)]
                    )
            ToastNotification.show_message("审计历史已导出", level="OK")
        except Exception as exc:
            ToastNotification.show_message(
                f"导出失败: {exc}",
                level="ERROR",
            )

    def _on_scan(self) -> None:
        if self._scan_thread and self._scan_thread.isRunning():
            return

        self._scan_log.clear()
        self._vuln_table.setRowCount(0)
        self._btn_scan.setEnabled(False)
        self._btn_scan.setText("扫描中...")
        self._scan_score_lbl.setText("健康分数: --")
        self._score_bar.setValue(0)

        self._scan_thread = _ScanThread(parent=self)
        self._scan_thread.log_line.connect(self._scan_log.append)
        self._scan_thread.finished_ok.connect(self._on_scan_done)
        self._scan_thread.error_occurred.connect(
            lambda error: (
                self._scan_log.append(f"[错误] {error}"),
                ToastNotification.show_message(
                    f"扫描失败: {error[:60]}",
                    level="ERROR",
                ),
            )
        )
        self._scan_thread.finished.connect(
            lambda: (
                self._btn_scan.setEnabled(True),
                self._btn_scan.setText("开始扫描"),
            )
        )
        self._scan_thread.start()
        ToastNotification.show_message("AI 逻辑扫描已开始", level="INFO")

    def _on_scan_done(self, report: dict) -> None:
        score = report.get("health_score", 0)
        vulnerabilities = report.get("vulnerabilities", [])

        status_name = STATUS_SUCCESS if score >= 90 else (STATUS_RUNNING if score >= 70 else STATUS_ERROR)
        set_status_label(self._scan_score_lbl, f"健康分数: {score}", status_name)
        color = "#10B981" if score >= 90 else ("#F59E0B" if score >= 70 else "#EF4444")
        self._score_bar.setStyleSheet(
            f"QProgressBar::chunk{{background:{color};border-radius:4px;}}"
        )
        self._score_bar.setValue(score)

        self._vuln_table.setRowCount(0)
        for vulnerability in vulnerabilities:
            row = self._vuln_table.rowCount()
            self._vuln_table.insertRow(row)
            nodes_text = ", ".join(vulnerability.get("nodes", [])[:3])
            severity = str(vulnerability.get("severity", "Unknown"))
            severity_display = self._display_severity(severity)
            values = [
                vulnerability.get("id", ""),
                vulnerability.get("type", ""),
                nodes_text,
                severity_display,
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                if col == 3 and severity.lower() == "high":
                    item.setForeground(Qt.GlobalColor.red)
                self._vuln_table.setItem(row, col, item)

        ToastNotification.show_message(
            f"扫描完成 | 分数={score} | 漏洞={len(vulnerabilities)}",
            level="OK",
        )

    def _on_gen_report(self) -> None:
        try:
            from yolov8.core.security.logic_vulnerability_scanner import logic_scanner

            report = logic_scanner.get_resilience_report()
            vulnerabilities = report.get("vulnerabilities", [])
            lines = [
                "=" * 60,
                "                    YOLOv8 安全报告",
                "=" * 60,
                "",
                f"  AI 逻辑健康分数:        {report.get('health_score', 'N/A')} / 100",
                f"  已验证逻辑链:           {report.get('verified_logic_chains', 0)}",
                f"  已知漏洞数量:           {len(vulnerabilities)}",
                "",
            ]

            if vulnerabilities:
                lines.append("  漏洞详情:")
                for vuln in vulnerabilities:
                    lines.append(
                        "    "
                        f"[{self._display_severity(vuln.get('severity', '?'))}] "
                        f"{vuln.get('id', '')} | "
                        f"类型={vuln.get('type', '')} | "
                        f"节点={', '.join(vuln.get('nodes', [])[:3])}"
                    )
                lines.append("")

            try:
                from yolov8.core.security.audit_engine import AuditEngine

                engine = AuditEngine()
                history = engine.get_history(limit=500)
                error_count = sum(
                    1
                    for item in history
                    if str(item.get("result", "")).lower()
                    in ("error", "fail", "blocked")
                )
                lines.extend(
                    [
                        f"  近期审计记录:           {len(history)}",
                        f"  错误/阻断记录:          {error_count}",
                    ]
                )
            except Exception:
                lines.append("  审计统计:               暂不可用")

            lines.extend(["", "=" * 60, "  建议:"])
            score = report.get("health_score", 0)
            if score >= 90:
                lines.append(
                    "  当前系统逻辑健康，请继续保持回归监控。"
                )
            elif score >= 70:
                lines.append(
                    "  请复核高亮逻辑链，并优先修补中风险缺口。"
                )
            else:
                lines.append(
                    "  已检测到高风险问题，请立即复核规则与逻辑依赖。"
                )
            lines.append("=" * 60)

            self._report_display.setPlainText("\n".join(lines))
            ToastNotification.show_message("安全报告已生成", level="OK")
        except Exception as exc:
            ToastNotification.show_message(
                f"报告生成失败: {exc}",
                level="ERROR",
            )

    @staticmethod
    def _display_result(result: object) -> str:
        mapping = {
            "ok": "正常",
            "success": "成功",
            "allowed": "已允许",
            "error": "错误",
            "fail": "失败",
            "blocked": "已阻断",
        }
        text = str(result)
        return mapping.get(text.lower(), text)

    @staticmethod
    def _display_severity(severity: object) -> str:
        mapping = {
            "high": "高危",
            "medium": "中危",
            "low": "低危",
            "unknown": "未知",
        }
        text = str(severity)
        return mapping.get(text.lower(), text)


install_security_hub_page_sections(SecurityHubPage)


__all__ = ["SecurityHubPage"]
