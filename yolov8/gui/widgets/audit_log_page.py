#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
审计日志页面。

功能：
  - 查询与筛选告警审计记录
  - 按标签页查看概览、明细与统计
  - 支持将查询结果导出为 CSV
  - 提供面向工业巡检场景的审计追溯 UI

本页面使用 PySide6 构建，并对接 yolov8.core.audit_logger。
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

from PySide6.QtCore import QThread, QTimer, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QFileDialog,
    QMessageBox,
    QPushButton,
    QTableWidgetItem,
    QWidget,
)

from yolov8.gui.utils.open_path import open_path
from yolov8.gui.widgets.audit_log_page_helpers import (
    _QueryThread,
    _SummaryCard as _SummaryCard,
    _make_table as _make_table,
)
from yolov8.gui.widgets.audit_log_page_sections import (
    install_audit_log_page_sections,
)
from yolov8.utils.ops_feature_hub import (
    build_alert_ticket_summary,
    create_alert_ticket,
    export_production_review_report,
    list_alert_tickets,
    update_alert_ticket,
)


logger = logging.getLogger(__name__)

# 视觉常量
_CYAN      = "#58A6FF"
_GREEN     = "#3FB950"
_YELLOW    = "#D29922"
_RED       = "#F85149"
_TEXT_DIM  = "#8B949E"

_EVIDENCE_STATUS = {
    "disabled": ("未启用", _TEXT_DIM),
    "expired": ("已过期", _TEXT_DIM),
    "failed": ("生成失败", _RED),
    "pending": ("生成中", _YELLOW),
    "ready": ("已就绪", _GREEN),
}

_OPS_STATUS_LABELS = {
    "configured": "配置已更新",
    "failed": "切换失败",
    "interrupted": "切换中断",
    "requested": "切换请求",
    "succeeded": "切换成功",
    "unchanged": "无需切换",
    "validation_rejected": "校验拒绝",
}

class AuditLogPage(QWidget):
    """工业巡检审计日志追溯面板。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._query_thread: Optional[QThread] = None
        self._alert_rows: list[dict] = []
        self._ticket_rows = []
        self._setup_ui()
        if hasattr(self, "_tbl_tickets"):
            self._tbl_tickets.itemSelectionChanged.connect(self._on_ticket_selection_changed)
        # 默认查询今天的数据
        QTimer.singleShot(500, self._on_query)

    # ------------------------------------------------------------------
    # 业务逻辑
    # ------------------------------------------------------------------

    def _set_status(self, text: str, object_name: str = "MutedText") -> None:
        self._status_lbl.setText(text)
        self._status_lbl.setStyleSheet("")
        self._status_lbl.setObjectName(object_name)
        self._status_lbl.style().unpolish(self._status_lbl)
        self._status_lbl.style().polish(self._status_lbl)

    def _get_time_range(self):
        start_dt = self._date_start.date().toPython()
        end_dt   = self._date_end.date().toPython() + timedelta(days=1)
        start_ts = datetime(start_dt.year, start_dt.month, start_dt.day).timestamp()
        end_ts   = datetime(end_dt.year, end_dt.month, end_dt.day).timestamp()
        return start_ts, end_ts

    def _on_query(self):
        try:
            from yolov8.core.audit_logger import AuditLogger
            al = AuditLogger.instance()
        except Exception as exc:
            self._set_status(f"❌ 无法连接审计数据库: {exc}", "StatusErrorLabel")
            return

        start, end = self._get_time_range()
        proto_filter = self._proto_combo.currentText()
        proto = None if proto_filter == "全部" else proto_filter

        self._set_status("⏳ 正在查询数据库…", "StatusWarningLabel")
        self._btn_query.setEnabled(False)

        def _do_query():
            alerts = al.query_alerts(start, end)
            dets   = al.query_detections(start, end)
            ops    = al.query_protocol_ops(start, end, protocol=proto)
            ops_events = al.query_ops_events(start, end)
            summary = al.get_stats_summary(start, end)
            return [alerts, dets, ops, ops_events, summary]

        self._query_thread = _QueryThread(_do_query, parent=self)
        self._query_thread.finished.connect(self._on_query_done)
        self._query_thread.start()

    def _on_query_done(self, results: list):
        self._btn_query.setEnabled(True)
        if not results or len(results) < 4:
            self._set_status("⚠️ 查询无结果", "StatusWarningLabel")
            return

        if len(results) >= 5:
            alerts, dets, ops, ops_events, summary = results[:5]
        else:
            alerts, dets, ops, summary = results
            ops_events = []

        # 更新摘要卡片
        self._card_alerts.set_value(str(summary.get("alert_count", 0)))
        self._card_frames.set_value(str(summary.get("frame_count", 0)))
        self._card_avg_ms.set_value(f"{summary.get('avg_inference_ms', 0):.1f} ms")
        self._card_ops.set_value(str(summary.get("protocol_ops", 0)))
        self._card_ops_events.set_value(str(summary.get("ops_events", len(ops_events))))

        # 填充报警事件表
        self._fill_alerts_table(alerts)
        # 填充检测统计表
        self._fill_dets_table(dets)
        # 填充协议操作表
        self._fill_ops_table(ops)
        self._fill_ops_events_table(ops_events)
        self._refresh_ticket_table()

        total = len(alerts) + len(dets) + len(ops) + len(ops_events)
        self._set_status(
            f"✅ 查询完成：报警 {len(alerts)} 条，检测统计 {len(dets)} 条，"
            f"协议操作 {len(ops)} 条，运维事件 {len(ops_events)} 条，共 {total} 条记录",
            "StatusSuccessLabel",
        )

    def _fill_alerts_table(self, rows: List[Dict]):
        tbl = self._tbl_alerts
        self._alert_rows = list(rows or [])
        tbl.setRowCount(len(rows))
        for i, row in enumerate(rows):
            ts_str = datetime.fromtimestamp(row.get("triggered_at", 0)).strftime("%Y-%m-%d %H:%M:%S")
            clip_path = row.get("clip_path") or ""
            clip_status = str(row.get("clip_status") or "").strip().lower()
            if not clip_status:
                clip_status = "ready" if clip_path else "disabled"
            status_text, status_color = _EVIDENCE_STATUS.get(
                clip_status,
                (clip_status or "未知", _TEXT_DIM),
            )
            if clip_status == "ready" and not Path(clip_path).is_file():
                status_text, status_color = "文件缺失", _RED
            clip_error = str(row.get("clip_error") or "")
            vals = [
                str(row.get("id", "")),
                ts_str,
                f"CAM {row.get('camera_id', 0)}",
                row.get("rule_name", ""),
                str(row.get("matched_count", 0)),
                row.get("matched_classes", ""),
                row.get("actions_executed", ""),
                str(row.get("modbus_addr", "")),
                row.get("mqtt_topic", "") or "",
                status_text,
                "",
                clip_error,
            ]
            for j, val in enumerate(vals):
                item = QTableWidgetItem(val)
                if j == 3:
                    item.setForeground(QColor(_RED))
                elif j == 9:
                    item.setForeground(QColor(status_color))
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                elif j == 11 and clip_error:
                    item.setForeground(QColor(_RED))
                    item.setToolTip(clip_error)
                tbl.setItem(i, j, item)

            # 录像列：放入播放按鈕或状态提示
            if clip_path:
                btn = QPushButton("▶ 播放")
                btn.setObjectName("BtnSecondary")
                btn.setToolTip(clip_path)
                btn.clicked.connect(lambda _, p=clip_path: self._play_clip(p))
                tbl.setCellWidget(i, 10, btn)
            else:
                placeholder = QTableWidgetItem("—")
                placeholder.setForeground(QColor(_TEXT_DIM))
                placeholder.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                tbl.setItem(i, 10, placeholder)

    def _fill_dets_table(self, rows: List[Dict]):
        tbl = self._tbl_dets
        tbl.setRowCount(len(rows))
        for i, row in enumerate(rows):
            ts_str = datetime.fromtimestamp(row.get("ts", 0)).strftime("%Y-%m-%d %H:%M:%S")
            ms = row.get("inference_ms", 0.0)
            color = _GREEN if ms < 50 else (_YELLOW if ms < 100 else _RED)
            vals = [
                str(row.get("id", "")),
                ts_str,
                str(row.get("frame_id", 0)),
                str(row.get("total_objects", 0)),
                row.get("class_summary", ""),
                f"{ms:.1f}",
            ]
            for j, val in enumerate(vals):
                item = QTableWidgetItem(val)
                if j == 5:
                    item.setForeground(QColor(color))
                tbl.setItem(i, j, item)

    def _fill_ops_table(self, rows: List[Dict]):
        tbl = self._tbl_ops
        tbl.setRowCount(len(rows))
        for i, row in enumerate(rows):
            ts_str = datetime.fromtimestamp(row.get("ts", 0)).strftime("%Y-%m-%d %H:%M:%S")
            success = bool(row.get("success", 1))
            vals = [
                str(row.get("id", "")),
                ts_str,
                row.get("protocol", ""),
                row.get("operation", ""),
                row.get("target", ""),
                row.get("payload", "")[:60],
                "✅ 成功" if success else "❌ 失败",
            ]
            for j, val in enumerate(vals):
                item = QTableWidgetItem(val)
                if j == 2:
                    item.setForeground(QColor(_CYAN if row.get("protocol") == "modbus" else _YELLOW))
                if j == 6:
                    item.setForeground(QColor(_GREEN if success else _RED))
                tbl.setItem(i, j, item)

    def _fill_ops_events_table(self, rows: List[Dict]):
        table = self._tbl_ops_events
        table.setRowCount(len(rows))
        for row_index, row in enumerate(rows):
            payload_value = row.get("payload", "")
            try:
                payload = json.loads(payload_value) if isinstance(payload_value, str) else payload_value
            except (TypeError, ValueError):
                payload = {}
            if not isinstance(payload, dict):
                payload = {}
            status = str(payload.get("status", ""))
            error_or_detail = str(payload.get("error") or payload_value or "")
            values = [
                str(row.get("id", "")),
                datetime.fromtimestamp(row.get("ts", 0)).strftime("%Y-%m-%d %H:%M:%S"),
                str(row.get("event_type", "")),
                _OPS_STATUS_LABELS.get(status, status),
                str(payload.get("operator", "")),
                str(payload.get("requested_model", "")),
                str(payload.get("previous_model", "")),
                str(payload.get("restored_model", "")),
                error_or_detail[:120],
                str(payload.get("operation_id", "")),
            ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if column == 3:
                    if status in {"succeeded", "configured", "unchanged"}:
                        item.setForeground(QColor(_GREEN))
                    elif status in {"failed", "validation_rejected"}:
                        item.setForeground(QColor(_RED))
                    elif status == "interrupted":
                        item.setForeground(QColor(_YELLOW))
                table.setItem(row_index, column, item)

    def _selected_alert_row(self) -> Optional[Dict]:
        items = self._tbl_alerts.selectedItems()
        if not items:
            return None
        row = items[0].row()
        if 0 <= row < len(self._alert_rows):
            return self._alert_rows[row]
        return None

    def _selected_ticket_record(self):
        items = self._tbl_tickets.selectedItems()
        if not items:
            return None
        row = items[0].row()
        if 0 <= row < len(self._ticket_rows):
            return self._ticket_rows[row]
        return None

    def _refresh_ticket_table(self) -> None:
        if not hasattr(self, "_tbl_tickets"):
            return
        self._ticket_rows = list_alert_tickets()
        table = self._tbl_tickets
        table.setRowCount(len(self._ticket_rows))
        for row, ticket in enumerate(self._ticket_rows):
            values = [
                ticket.ticket_id,
                ticket.alert_id,
                ticket.status,
                ticket.severity,
                ticket.assignee or "未分配",
                "是" if ticket.is_false_positive else "否",
                ticket.updated_at,
                ticket.note or "",
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                if col == 2:
                    if ticket.status == "已处理":
                        item.setForeground(QColor(_GREEN))
                    elif ticket.status == "误报关闭":
                        item.setForeground(QColor(_YELLOW))
                    else:
                        item.setForeground(QColor(_RED))
                table.setItem(row, col, item)

    def _on_ticket_selection_changed(self) -> None:
        ticket = self._selected_ticket_record()
        if ticket is None:
            return
        self._set_status(build_alert_ticket_summary(ticket), "MutedText")

    def _on_create_ticket_from_alert(self) -> None:
        alert_row = self._selected_alert_row()
        if not alert_row:
            QMessageBox.information(self, "提示", "请先在告警事件页选择一条告警记录。")
            return
        ticket = create_alert_ticket(alert_row)
        self._refresh_ticket_table()
        self._set_status(f"✅ 已生成工单：{ticket.ticket_id}", "StatusSuccessLabel")

    def _on_mark_ticket_resolved(self) -> None:
        ticket = self._selected_ticket_record()
        if ticket is None:
            QMessageBox.information(self, "提示", "请先在工单闭环页选择一条工单记录。")
            return
        updated = update_alert_ticket(
            ticket.ticket_id,
            status="已处理",
            note="已在 GUI 中完成处置",
            is_false_positive=False,
        )
        self._refresh_ticket_table()
        self._set_status(f"✅ 工单已标记为已处理：{updated.ticket_id}", "StatusSuccessLabel")

    def _on_mark_ticket_false_positive(self) -> None:
        ticket = self._selected_ticket_record()
        if ticket is None:
            QMessageBox.information(self, "提示", "请先在工单闭环页选择一条工单记录。")
            return
        updated = update_alert_ticket(
            ticket.ticket_id,
            status="误报关闭",
            note="已在 GUI 中标记为误报",
            is_false_positive=True,
        )
        self._refresh_ticket_table()
        self._set_status(f"⚠️ 工单已标记为误报：{updated.ticket_id}", "StatusWarningLabel")

    def _on_export(self):
        tab_idx = self._tabs.currentIndex()
        if tab_idx >= 4:   # 工单与存储配额 Tab 无 CSV 导出
            return
        table_name = ["alert_events", "detection_stats", "protocol_ops", "ops_events"][tab_idx]
        tab_label  = ["报警事件", "检测统计", "协议操作", "运维事件"][tab_idx]

        path, _ = QFileDialog.getSaveFileName(
            self, f"导出{tab_label} CSV",
            f"audit_{table_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            "CSV 文件 (*.csv)"
        )
        if not path:
            return

        try:
            from yolov8.core.audit_logger import AuditLogger
            al = AuditLogger.instance()
            start, end = self._get_time_range()
            csv_str = al.export_csv(table_name, start, end)
            with open(path, "w", encoding="utf-8-sig", newline="") as f:
                f.write(csv_str)
            QMessageBox.information(self, "导出成功",
                                    f"已导出 {len(csv_str.splitlines())} 条记录到：\n{path}")
        except Exception as exc:
            QMessageBox.critical(self, "导出失败", str(exc))

    def _on_export_review_report(self):
        start, end = self._get_time_range()
        proto_filter = self._proto_combo.currentText()
        proto = None if proto_filter == "全部" else proto_filter
        try:
            report = export_production_review_report(
                start,
                end,
                protocol=proto,
            )
            selected_ticket = self._selected_ticket_record()
            if selected_ticket is not None:
                update_alert_ticket(
                    selected_ticket.ticket_id,
                    status=selected_ticket.status,
                    review_report_path=report.markdown_path,
                )
            self._refresh_ticket_table()
            self._set_status(
                f"✅ 复盘报告已导出：{report.event_count} 条事件，{report.markdown_path}",
                "StatusSuccessLabel",
            )
            QMessageBox.information(
                self,
                "复盘报告已导出",
                f"已生成生产运行复盘报告：\n{report.markdown_path}\n\n"
                f"同时导出 CSV 和 JSON，事件数：{report.event_count}",
            )
        except Exception as exc:
            self._set_status(f"❌ 复盘报告导出失败: {exc}", "StatusErrorLabel")
            QMessageBox.critical(self, "复盘报告导出失败", str(exc))

    # ── NVR 取证接口 ───────────────────────────────────────

    def _on_nvr_toggle(self, checked: bool) -> None:
        """切换 NVR 录像取证开关。"""
        clipper = None
        try:
            if checked:
                from yolov8.core.nvr_clipper import NVRClipper
                from yolov8.core.alert_rule_engine import AlertRuleEngine
                from yolov8.utils.common.env_config import get_config_manager

                cfg = get_config_manager()
                clipper = NVRClipper.instance_from_config(cfg)
                clipper.set_enabled(True)
                clipper.start()
                AlertRuleEngine.instance().enable_nvr(True)
                self._nvr_dir_lbl.setText(f"录像目录: {clipper.clips_dir}")
                self._set_status(
                    "✅ NVR 取证录像已开启，可在报警事件表中点击《▶ 播放》查看录像",
                    "StatusSuccessLabel",
                )
            else:
                from yolov8.core.nvr_clipper import NVRClipper
                from yolov8.core.alert_rule_engine import AlertRuleEngine

                AlertRuleEngine.instance().enable_nvr(False)
                clipper = NVRClipper.existing_instance()
                if clipper is not None:
                    clipper.set_enabled(False)
                    if not clipper.stop():
                        raise RuntimeError("NVR 录像线程未在配置时限内退出")
                self._nvr_buf_lbl.setText("缓冲帧数: 0")
                self._set_status("⚪️ NVR 取证录像已关闭", "MutedText")
        except Exception as exc:
            if checked:
                try:
                    from yolov8.core.alert_rule_engine import AlertRuleEngine

                    AlertRuleEngine.instance().enable_nvr(False)
                    if clipper is not None:
                        clipper.set_enabled(False)
                        clipper.stop()
                except Exception as cleanup_exc:
                    logger.error("Failed to roll back NVR state after toggle error: %s", cleanup_exc)
                previous = self._nvr_chk.blockSignals(True)
                self._nvr_chk.setChecked(False)
                self._nvr_chk.blockSignals(previous)
            self._set_status(f"❌ NVR 切换失败: {exc}", "StatusErrorLabel")

    def _refresh_nvr_stats(self) -> None:
        """定时刷新 NVR 缓冲与审计投递状态。"""
        try:
            from yolov8.core.nvr_clipper import NVRClipper
            clipper = NVRClipper.existing_instance()
            if clipper is not None:
                self._nvr_buf_lbl.setText(
                    f"缓冲帧数: {clipper.buffer_size} | "
                    f"待处理切片: {clipper.pending_task_count}"
                )
        except Exception as exc:
            logger.debug("Failed to refresh NVR buffer statistics: %s", exc)

        try:
            from yolov8.core.audit_logger import AuditLogger

            audit = AuditLogger.existing_instance()
            if audit is None:
                return
            stats = audit.get_delivery_stats()
            self._audit_delivery_lbl.setText(
                "审计写入: "
                f"{'运行中' if stats['running'] else '已停止'} | "
                f"待处理: {stats['queue_depth']} | "
                f"重试: {stats['retry_attempts']} | "
                f"失败: {stats['failed_records']} | "
                f"丢弃: {stats['dropped_records']}"
            )
            self._audit_delivery_lbl.setObjectName(
                "StatusErrorLabel"
                if stats["writer_error"] or stats["failed_records"] or stats["dropped_records"]
                else "MutedText"
            )
            self._audit_delivery_lbl.style().unpolish(self._audit_delivery_lbl)
            self._audit_delivery_lbl.style().polish(self._audit_delivery_lbl)
        except Exception as exc:
            logger.debug("Failed to refresh audit delivery statistics: %s", exc)

    def _play_clip(self, clip_path: str) -> None:
        """调用系统默认播放器打开取证录像。"""
        from pathlib import Path
        p = Path(clip_path)
        if not p.exists():
            QMessageBox.warning(self, "文件不存在",
                                f"取证录像文件不存在：\n{clip_path}")
            return
        try:
            open_path(p)
        except Exception as exc:
            QMessageBox.critical(self, "播放失败", str(exc))

    def _on_open_clips_dir(self) -> None:
        """在文件资源管理器中打开取证目录。"""
        from pathlib import Path
        try:
            from yolov8.core.nvr_clipper import NVRClipper
            clipper = NVRClipper.existing_instance()
            if clipper is not None:
                clips_dir = clipper.clips_dir
            else:
                from yolov8.utils.common.env_config import get_config_manager

                clips_dir = Path(str(get_config_manager().get("nvr.clip_dir")))
        except Exception:
            clips_dir = Path("data/nvr_clips")
        clips_dir.mkdir(parents=True, exist_ok=True)
        try:
            open_path(clips_dir)
        except Exception as exc:
            QMessageBox.warning(self, "打开目录失败", str(exc))

install_audit_log_page_sections(AuditLogPage)
