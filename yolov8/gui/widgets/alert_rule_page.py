#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
工控报警规则联动看板 (AlertRulePage)
由 GUI 智能体维护 — 严禁直接调用模型推理或修改规则引擎核心逻辑

功能：
  - 规则列表展示（名称/状态/触发类名/冷却时间）
  - 新建 / 编辑 / 删除规则（弹窗表单）
  - 实时报警事件推流（时间线形式追加）
  - 规则测试：输入模拟检测结果，验证规则是否命中
  - 一键启用/禁用所有规则
"""

from __future__ import annotations

import logging

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QSplitter,
    QMessageBox,
)

from yolov8.gui.widgets.gui_defaults import get_gui_int_default
from yolov8.gui.widgets.alert_rule_dialog import _RuleEditDialog
from yolov8.gui.widgets.alert_rule_panels import install_alert_rule_page_panels
from yolov8.gui.widgets.alert_rule_runtime import install_alert_rule_page_runtime

logger = logging.getLogger(__name__)


class AlertRulePage(QWidget):
    """工控报警规则联动看板主视图。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._engine = None
        self._setup_ui()
        self._engine_init_timer = QTimer(self)
        self._engine_init_timer.setSingleShot(True)
        self._engine_init_timer.setInterval(
            get_gui_int_default("alert_rules.engine_init_delay_ms")
        )
        self._engine_init_timer.timeout.connect(self._init_engine)
        self._engine_init_timer.start()

    # ------------------------------------------------------------------
    # UI 构建
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        root.addWidget(self._make_header())

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setObjectName("AlertRuleSplitter")
        splitter.setHandleWidth(4)
        splitter.addWidget(self._make_rule_panel())
        splitter.addWidget(self._make_event_panel())
        splitter.setSizes([560, 600])
        root.addWidget(splitter, 1)

        self._status = QLabel("就绪 — 规则引擎未启动")
        self._status.setObjectName("MutedText")
        root.addWidget(self._status)

    def _make_header(self) -> QWidget:
        w = QWidget()
        w.setObjectName("AlertRuleHeader")
        h = QHBoxLayout(w)
        h.setContentsMargins(16, 12, 16, 12)
        h.setSpacing(12)

        icon = QLabel("⚡")
        icon.setObjectName("AlertRuleIcon")
        icon.setFixedSize(36, 36)
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        h.addWidget(icon)

        col = QVBoxLayout()
        col.setSpacing(2)
        title = QLabel("工控报警规则联动引擎")
        title.setObjectName("AlertRulePageTitle")
        col.addWidget(title)
        sub = QLabel("检测结果 → 规则匹配 → TTS 语音 / Webhook / 串口 PLC 多动作联动")
        sub.setObjectName("SecondaryText")
        col.addWidget(sub)
        h.addLayout(col, 1)

        self._rule_count_lbl = QLabel("规则：加载中")
        self._rule_count_lbl.setObjectName("AlertRuleCount")
        h.addWidget(self._rule_count_lbl)
        return w

    def closeEvent(self, event) -> None:
        self._engine_init_timer.stop()
        engine = self._engine
        self._engine = None
        unregister = getattr(engine, "unregister_listener", None)
        if callable(unregister):
            unregister(self._on_alert_event)
        super().closeEvent(event)

    # ------------------------------------------------------------------
    # 规则 CRUD 槽函数
    # ------------------------------------------------------------------

    def _on_add_rule(self) -> None:
        dlg = _RuleEditDialog(parent=self)
        if dlg.exec() == dlg.DialogCode.Accepted and self._engine:
            rule = dlg.get_rule()
            self._engine.add_rule(rule)
            self._refresh_rule_table()
            self._rule_count_lbl.setText(f"规则：{len(self._engine.get_rules())} 条")

    def _on_edit_rule(self) -> None:
        rule_id = self._selected_rule_id()
        if not rule_id or not self._engine:
            return
        rules = {r.id: r for r in self._engine.get_rules()}
        rule = rules.get(rule_id)
        if not rule:
            return
        dlg = _RuleEditDialog(rule=rule, parent=self)
        if dlg.exec() == dlg.DialogCode.Accepted:
            updated = dlg.get_rule()
            self._engine.update_rule(updated)
            self._refresh_rule_table()

    def _on_delete_rule(self) -> None:
        rule_id = self._selected_rule_id()
        if not rule_id or not self._engine:
            return
        reply = QMessageBox.question(
            self,
            "确认删除",
            "确定要删除该规则吗？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self._engine.remove_rule(rule_id)
            self._refresh_rule_table()
            self._rule_count_lbl.setText(f"规则：{len(self._engine.get_rules())} 条")


install_alert_rule_page_panels(AlertRulePage)
install_alert_rule_page_runtime(AlertRulePage)


__all__ = ["AlertRulePage"]
