#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SecurityHubPage 的辅助线程与共享样式。"""
from __future__ import annotations

import logging

from PySide6.QtCore import QThread, Signal

logger = logging.getLogger(__name__)

_TABLE_STYLE = (
    "QTableWidget{background:#0D1117;color:#D1D5DB;border:none;font-size:11px;}"
    "QHeaderView::section{background:#161B22;color:#9CA3AF;border:none;padding:4px;}"
    "QTableWidget::item:alternate{background:#111827;}"
)
_LOG_STYLE = (
    "background:#080B14;color:#9CA3AF;"
    "font-family:'Cascadia Code','Consolas','Courier New';font-size:11px;border:none;"
)
_MUTED_STYLE = "color:#6B7280; font-size:11px;"


class _ScanThread(QThread):
    log_line = Signal(str)
    finished_ok = Signal(dict)
    error_occurred = Signal(str)

    def run(self) -> None:
        try:
            from yolov8.core.security.logic_vulnerability_scanner import logic_scanner

            self.log_line.emit("正在启动 AI 逻辑漏洞压力测试...")
            for idx in range(20):
                kg_nodes = [f"node_{idx}", f"node_{idx + 1}", f"rule_{idx}"]
                rules = [{"id": f"R{idx}", "condition": "A -> B"}]
                vuln = logic_scanner.perform_stress_test(kg_nodes, rules)
                if vuln:
                    self.log_line.emit(
                        "[警告] "
                        f"漏洞={vuln['id']} | 类型={vuln['type']} | "
                        f"严重级别={vuln['severity']}"
                    )
                else:
                    self.log_line.emit(f"第 {idx + 1:02d}/20 轮 | 通过")

            self.log_line.emit("正在执行形式化验证...")
            ok = logic_scanner.formal_verification([f"chain_{x}" for x in range(10)])
            self.log_line.emit(f"形式化验证 | {'通过' if ok else '失败'}")

            report = logic_scanner.get_resilience_report()
            self.log_line.emit(
                "摘要 | "
                f"健康分数={report.get('health_score', 0)} | "
                f"已验证逻辑链={report.get('verified_logic_chains', 0)} | "
                f"漏洞数={len(report.get('vulnerabilities', []))}"
            )
            self.finished_ok.emit(report)
        except Exception as exc:
            logger.error("ScanThread error: %s", exc, exc_info=True)
            self.error_occurred.emit(str(exc))


__all__ = ["_LOG_STYLE", "_MUTED_STYLE", "_ScanThread", "_TABLE_STYLE"]
