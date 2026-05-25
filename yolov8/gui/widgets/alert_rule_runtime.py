#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Alert rule runtime helpers extracted from AlertRulePage."""

from __future__ import annotations

import datetime
import logging

from PySide6.QtCore import Q_ARG, QMetaObject, Qt
from PySide6.QtWidgets import QTableWidgetItem

logger = logging.getLogger(__name__)

_TEXT_DIM = "#374151"
_TEXT_MUTED = "#6B7280"
_SUCCESS = "#10B981"
_ERROR = "#EF4444"
_WARN = "#F59E0B"
_ORANGE = "#F97316"


def _init_engine(self) -> None:
    try:
        from yolov8.core.alert_rule_engine import AlertRuleEngine

        self._engine = AlertRuleEngine()
        count = self._engine.load_rules()
        self._engine.register_listener(self._on_alert_event)
        self._refresh_rule_table()
        self._rule_count_lbl.setText(f"规则：{count} 条")
        self._status.setText(f"规则引擎就绪 — {count} 条规则已加载")
        self._status.setStyleSheet(
            f"color: {_SUCCESS}; font-size: 10px; padding: 4px 8px;"
        )
        self._stat_active._val_lbl.setText(
            str(sum(1 for rule in self._engine.get_rules() if rule.enabled))
        )
    except Exception as exc:
        logger.error(f"[AlertRulePage] 引擎初始化失败: {exc}")
        self._status.setText(f"引擎加载失败: {exc}")
        self._status.setStyleSheet(
            f"color: {_ERROR}; font-size: 10px; padding: 4px 8px;"
        )


def _refresh_rule_table(self) -> None:
    if not self._engine:
        return

    rules = self._engine.get_rules()
    self._rule_table.setRowCount(0)
    for rule in rules:
        row = self._rule_table.rowCount()
        self._rule_table.insertRow(row)

        enabled_item = QTableWidgetItem("✔" if rule.enabled else "✕")
        enabled_item.setForeground(
            Qt.GlobalColor.green if rule.enabled else Qt.GlobalColor.red
        )
        enabled_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        self._rule_table.setItem(row, 0, enabled_item)
        self._rule_table.setItem(row, 1, QTableWidgetItem(rule.name))
        self._rule_table.setItem(row, 2, QTableWidgetItem(rule.condition.class_name or "*"))
        self._rule_table.setItem(row, 3, QTableWidgetItem(f"{rule.condition.min_conf:.0%}"))
        self._rule_table.setItem(row, 4, QTableWidgetItem(f"{rule.cooldown_sec:.0f}s"))
        self._rule_table.item(row, 1).setData(Qt.ItemDataRole.UserRole, rule.id)
    _refresh_replay_filter_options(self, rules)


def _selected_rule_id(self):
    items = self._rule_table.selectedItems()
    if not items:
        return None
    row = items[0].row()
    item = self._rule_table.item(row, 1)
    return item.data(Qt.ItemDataRole.UserRole) if item else None


def _on_alert_event(self, event) -> None:
    QMetaObject.invokeMethod(
        self,
        "_append_event_log",
        Qt.ConnectionType.QueuedConnection,
        Q_ARG(str, self._format_event(event)),
    )
    try:
        from yolov8.core.alert_popup_bridge import AlertPopupBridge

        AlertPopupBridge.instance().trigger(
            {
                "rule_id": event.rule_id,
                "rule_name": event.rule_name,
                "cam_id": event.cam_id,
                "timestamp": event.triggered_at,
                "matched_classes": event.matched_classes,
            }
        )
    except Exception:
        pass


def _format_event(self, event) -> str:
    ts = datetime.datetime.fromtimestamp(event.triggered_at).strftime("%H:%M:%S")
    return (
        f'<span style="color:{_TEXT_DIM}">[{ts}]</span> '
        f'<span style="color:{_ORANGE}; font-weight:600">⚡ {event.rule_name}</span> '
        f'<span style="color:{_TEXT_MUTED}"> — 命中 {event.matched_count} 个目标'
        f'  动作: {", ".join(event.actions_executed)}</span>'
    )


def _append_event_log(self, html: str) -> None:
    self._event_log.append(html)
    current = int(self._stat_total._val_lbl.text() or "0")
    self._stat_total._val_lbl.setText(str(current + 1))
    self._stat_last._val_lbl.setText(datetime.datetime.now().strftime("%H:%M:%S"))


def _clear_events(self) -> None:
    self._event_log.clear()
    self._stat_total._val_lbl.setText("0")
    self._stat_last._val_lbl.setText("—")


def _on_save_rules(self) -> None:
    if self._engine:
        ok = self._engine.save_rules()
        self._status.setText("规则已保存到文件" if ok else "保存失败")
        self._status.setStyleSheet(
            f"color: {_SUCCESS if ok else _ERROR}; font-size: 10px; padding: 4px 8px;"
        )


def _toggle_all(self, enabled: bool) -> None:
    if not self._engine:
        return
    for rule in self._engine.get_rules():
        rule.enabled = enabled
    self._refresh_rule_table()
    active = sum(1 for rule in self._engine.get_rules() if rule.enabled)
    self._stat_active._val_lbl.setText(str(active))


def _on_test_rule(self) -> None:
    if not self._engine:
        return

    cls = self._test_class.text().strip() or "test_class"
    conf = self._test_conf.value()
    detections = [{"class_name": cls, "conf": conf}]
    events = self._engine.evaluate(detections)
    if events:
        for event in events:
            self._event_log.append(
                f'<span style="color:{_WARN}">🧪 [测试] 规则命中: {event.rule_name}'
                f"  (类:{cls} conf:{conf:.0%})</span>"
            )
    else:
        self._event_log.append(
            f'<span style="color:{_TEXT_DIM}">🧪 [测试] 无规则命中 (类:{cls} conf:{conf:.0%})</span>'
        )


def _refresh_replay_filter_options(self, rules) -> None:
    if hasattr(self, "_replay_rule_combo"):
        current_rule = self._replay_rule_combo.currentData() or self._replay_rule_combo.currentText().strip()
        self._replay_rule_combo.blockSignals(True)
        self._replay_rule_combo.clear()
        self._replay_rule_combo.addItem("全部规则", userData="")
        for rule in rules or []:
            label = getattr(rule, "name", "") or getattr(rule, "id", "")
            value = getattr(rule, "id", "") or label
            self._replay_rule_combo.addItem(label, userData=value)
        index = self._replay_rule_combo.findData(current_rule)
        if index < 0 and current_rule:
            self._replay_rule_combo.setEditText(current_rule)
        else:
            self._replay_rule_combo.setCurrentIndex(index if index >= 0 else 0)
        self._replay_rule_combo.blockSignals(False)

    if hasattr(self, "_replay_camera_combo"):
        current_camera = self._replay_camera_combo.currentData() or self._replay_camera_combo.currentText().strip()
        self._replay_camera_combo.blockSignals(True)
        self._replay_camera_combo.clear()
        self._replay_camera_combo.addItem("全部摄像头", userData="")
        try:
            from yolov8.utils.ops_feature_hub import list_alert_tickets

            camera_ids = sorted(
                {
                    str(item.camera_id).strip()
                    for item in list_alert_tickets()
                    if str(item.camera_id).strip()
                }
            )
        except Exception:
            camera_ids = []
        for camera_id in camera_ids:
            self._replay_camera_combo.addItem(camera_id, userData=camera_id)
        index = self._replay_camera_combo.findData(current_camera)
        if index < 0 and current_camera:
            self._replay_camera_combo.setEditText(current_camera)
        else:
            self._replay_camera_combo.setCurrentIndex(index if index >= 0 else 0)
        self._replay_camera_combo.blockSignals(False)


def _combo_filter_value(combo) -> str:
    if combo is None:
        return ""
    value = combo.currentData()
    if value not in (None, ""):
        return str(value).strip()
    text = combo.currentText().strip()
    return "" if text.startswith("全部") else text


def _on_replay_simulation(self) -> None:
    ToastNotification = None
    try:
        from yolov8.gui.widgets.toast_notification import ToastNotification
        from yolov8.utils.ops_feature_hub import run_alert_rule_replay_simulation

        report = run_alert_rule_replay_simulation(
            start_at=self._replay_start_edit.dateTime().toString("yyyy-MM-dd HH:mm:ss"),
            end_at=self._replay_end_edit.dateTime().toString("yyyy-MM-dd HH:mm:ss"),
            camera_id=_combo_filter_value(getattr(self, "_replay_camera_combo", None)),
            rule_id=_combo_filter_value(getattr(self, "_replay_rule_combo", None)),
            ticket_id=self._replay_ticket_edit.text().strip() if hasattr(self, "_replay_ticket_edit") else "",
        )
        self._last_replay_report_id = getattr(report, "report_id", "")
    except Exception as exc:
        self._event_log.append(f'<span style="color:{_ERROR}">[仿真失败] {exc}</span>')
        try:
            if ToastNotification is None:
                from yolov8.gui.widgets.toast_notification import ToastNotification
            ToastNotification.show_message(f"告警策略仿真回放失败: {exc}", level="ERROR")
        except Exception:
            pass
        return
    lines = [
        f'<span style="color:{_WARN}; font-weight:600">[仿真回放] 已完成：{report.frame_count} 帧，'
        f"命中 {report.hit_count} 次，误报风险 {report.possible_false_positive_count}，"
        f"漏报风险 {report.missed_count}，冲突 {report.conflict_count}</span>",
        f'<span style="color:{_TEXT_MUTED}">筛选：{getattr(report, "filter_summary", "全部历史窗口")}</span>',
        f'<span style="color:{_TEXT_MUTED}">报告：{report.markdown_path}</span>',
    ]
    for finding in report.findings[:5]:
        lines.append(f'<span style="color:{_TEXT_MUTED}">- {finding}</span>')
    self._event_log.append("<br/>".join(lines))
    self._status.setText(f"告警策略仿真回放完成，报告已生成：{report.markdown_path}")
    try:
        ToastNotification.show_message("告警策略仿真回放已完成", level="OK")
    except Exception:
        pass


def _on_save_replay_ticket(self) -> None:
    from yolov8.gui.widgets.toast_notification import ToastNotification
    from yolov8.utils.ops_feature_hub import save_alert_replay_report_ticket

    report_id = getattr(self, "_last_replay_report_id", "")
    if not report_id:
        ToastNotification.show_message("请先执行一次历史仿真回放", level="INFO")
        return
    try:
        ticket = save_alert_replay_report_ticket(report_id)
    except Exception as exc:
        self._event_log.append(f'<span style="color:{_ERROR}">[复盘工单失败] {exc}</span>')
        ToastNotification.show_message(f"保存复盘工单失败: {exc}", level="ERROR")
        return
    self._event_log.append(
        f'<span style="color:{_WARN}">[复盘工单] 已生成工单 {ticket.ticket_id}，状态 {ticket.status}</span>'
    )
    ToastNotification.show_message("回放结果已保存为复盘工单", level="OK")


def _on_push_replay_false_positive(self) -> None:
    from yolov8.gui.widgets.toast_notification import ToastNotification
    from yolov8.utils.ops_feature_hub import push_alert_replay_false_positive_samples

    report_id = getattr(self, "_last_replay_report_id", "")
    if not report_id:
        ToastNotification.show_message("请先执行一次历史仿真回放", level="INFO")
        return
    try:
        samples = push_alert_replay_false_positive_samples(report_id)
    except Exception as exc:
        self._event_log.append(f'<span style="color:{_ERROR}">[主动学习失败] {exc}</span>')
        ToastNotification.show_message(f"送入主动学习池失败: {exc}", level="ERROR")
        return
    self._event_log.append(
        f'<span style="color:{_WARN}">[主动学习] 已送入 {len(samples)} 个疑似误报样本</span>'
    )
    ToastNotification.show_message(
        f"已送入主动学习池 {len(samples)} 个样本" if samples else "未找到可送入主动学习池的误报样本",
        level="OK" if samples else "WARN",
    )


def push_detections(self, detections: list) -> None:
    """由主控制台页面在每帧推理完成后调用，触发规则引擎求值。"""
    if self._engine:
        self._engine.evaluate(detections)


def _on_save_replay_ticket(self) -> None:
    from yolov8.gui.widgets.toast_notification import ToastNotification
    from yolov8.utils.ops_feature_hub import save_alert_replay_report_ticket

    report_id = getattr(self, "_last_replay_report_id", "")
    if not report_id:
        ToastNotification.show_message("请先执行一次历史仿真回放", level="INFO")
        return
    try:
        ticket = save_alert_replay_report_ticket(report_id)
    except Exception as exc:
        self._event_log.append(f'<span style="color:{_ERROR}">[复盘工单失败] {exc}</span>')
        ToastNotification.show_message(f"保存复盘工单失败: {exc}", level="ERROR")
        return
    self._event_log.append(
        f'<span style="color:{_WARN}">[复盘工单] 已生成工单 {ticket.ticket_id}，状态 {ticket.status}</span>'
    )
    ToastNotification.show_message("回放结果已保存为复盘工单", level="OK")


def _on_push_replay_false_positive(self) -> None:
    from yolov8.gui.widgets.toast_notification import ToastNotification
    from yolov8.utils.ops_feature_hub import push_alert_replay_false_positive_samples

    report_id = getattr(self, "_last_replay_report_id", "")
    if not report_id:
        ToastNotification.show_message("请先执行一次历史仿真回放", level="INFO")
        return
    try:
        samples = push_alert_replay_false_positive_samples(report_id)
    except Exception as exc:
        self._event_log.append(f'<span style="color:{_ERROR}">[主动学习失败] {exc}</span>')
        ToastNotification.show_message(f"送入主动学习池失败: {exc}", level="ERROR")
        return
    self._event_log.append(
        f'<span style="color:{_WARN}">[主动学习] 已送入 {len(samples)} 个疑似误报样本</span>'
    )
    ToastNotification.show_message(
        f"已送入主动学习池 {len(samples)} 个样本" if samples else "未找到可送入主动学习池的误报样本",
        level="OK" if samples else "WARN",
    )


def install_alert_rule_page_runtime(alert_rule_page_cls) -> None:
    for fn in [
        _init_engine,
        _refresh_rule_table,
        _selected_rule_id,
        _on_alert_event,
        _format_event,
        _append_event_log,
        _clear_events,
        _on_save_rules,
        _toggle_all,
        _on_test_rule,
        _on_replay_simulation,
        _on_save_replay_ticket,
        _on_push_replay_false_positive,
        push_detections,
    ]:
        setattr(alert_rule_page_cls, fn.__name__, fn)


__all__ = ["install_alert_rule_page_runtime"]
