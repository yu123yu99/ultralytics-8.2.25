"""Runtime Guard alert policy editor and event disposition panel."""

from __future__ import annotations

from typing import Any, Iterable, Mapping

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QStyle,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from yolov8.utils.runtime_guard_alert_policy import RuntimeGuardAlertPolicy


class RuntimeGuardAlertPanel(QWidget):
    """Editable alert policy and acknowledgement/recovery event table."""

    save_requested = Signal(dict)
    acknowledge_requested = Signal(list, str)
    recover_requested = Signal(list, str)
    retry_notification_requested = Signal(list)
    audit_export_requested = Signal(str)
    health_probe_requested = Signal()
    delivery_backup_requested = Signal()
    delivery_recovery_requested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("RuntimeGuardAlertPanel")
        self._events_by_id: dict[str, object] = {}
        self._all_events: list[object] = []
        self._controls: dict[str, QSpinBox | QDoubleSpinBox] = {}
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(7)

        policy_grid = QGridLayout()
        policy_grid.setHorizontalSpacing(7)
        policy_grid.setVerticalSpacing(5)
        definitions = [
            ("采样窗口", "sample_window", False, 2.0, 100.0, 1.0, " 次"),
            ("内存增长", "memory_growth_mb", True, 0.0, 16384.0, 64.0, " MB"),
            ("线程上限", "max_threads", False, 1.0, 10000.0, 10.0, ""),
            ("最低 FPS", "min_fps", True, 0.0, 240.0, 1.0, ""),
            ("连续异常", "consecutive_samples", False, 2.0, 100.0, 1.0, " 次"),
            ("显存阈值", "gpu_memory_pct", True, 0.0, 100.0, 1.0, "%"),
            ("温度阈值", "gpu_temperature_c", True, 0.0, 150.0, 1.0, "°C"),
            ("压力持续", "pressure_samples", False, 2.0, 100.0, 1.0, " 次"),
            ("告警冷却", "cooldown_minutes", True, 0.0, 1440.0, 5.0, " 分钟"),
        ]
        for index, (label_text, key, is_float, minimum, maximum, step, suffix) in enumerate(definitions):
            row = index // 3
            column = (index % 3) * 2
            label = QLabel(label_text)
            label.setObjectName("MutedText")
            control: QSpinBox | QDoubleSpinBox
            if is_float:
                control = QDoubleSpinBox()
                control.setDecimals(1)
                control.setRange(float(minimum), float(maximum))
                control.setSingleStep(float(step))
            else:
                control = QSpinBox()
                control.setRange(int(minimum), int(maximum))
                control.setSingleStep(int(step))
            control.setObjectName("RuntimeGuardPolicyInput")
            control.setSuffix(suffix)
            control.setFixedHeight(26)
            control.setMaximumWidth(132)
            self._controls[key] = control
            policy_grid.addWidget(label, row, column)
            policy_grid.addWidget(control, row, column + 1)
        for column in (1, 3, 5):
            policy_grid.setColumnStretch(column, 1)
        root.addLayout(policy_grid)

        self._policy_status = QLabel("策略参数来自统一配置", self)
        self._policy_status.hide()
        self._save_button = QPushButton("保存策略")
        self._save_button.setObjectName("BtnPrimary")
        self._save_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DialogSaveButton))
        self._save_button.clicked.connect(lambda: self.save_requested.emit(self.policy_values()))

        summary_row = QGridLayout()
        summary_row.setHorizontalSpacing(10)
        summary_row.setVerticalSpacing(3)
        self._lifecycle_summary = QLabel("告警 0 · 待确认 0 · 处理中 0 · 已恢复 0")
        self._lifecycle_summary.setObjectName("MutedText")
        self._lifecycle_summary.setMinimumHeight(18)
        summary_row.addWidget(self._lifecycle_summary, 0, 0)
        self._delivery_summary = QLabel("通知提交率 0.0% · 失败 0 · 耗尽 0")
        self._delivery_summary.setObjectName("MutedText")
        self._delivery_summary.setMinimumHeight(18)
        summary_row.addWidget(self._delivery_summary, 0, 1)
        self._notification_health = QLabel("通道状态：未检测")
        self._notification_health.setObjectName("MutedText")
        self._notification_health.setMinimumHeight(18)
        summary_row.addWidget(self._notification_health, 1, 0)
        self._probe_button = QPushButton("检测通道")
        self._probe_button.setObjectName("BtnSecondary")
        self._probe_button.setFixedHeight(32)
        self._probe_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_BrowserReload))
        self._probe_button.clicked.connect(self.health_probe_requested.emit)
        summary_row.addWidget(
            self._probe_button,
            1,
            1,
            alignment=Qt.AlignmentFlag.AlignRight,
        )
        self._delivery_store_health = QLabel("投递库：未检测")
        self._delivery_store_health.setObjectName("MutedText")
        self._delivery_store_health.setMinimumHeight(18)
        self._delivery_store_health.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Preferred,
        )
        summary_row.addWidget(self._delivery_store_health, 2, 0)
        self._backup_button = QPushButton("立即备份")
        self._backup_button.setObjectName("BtnSecondary")
        self._backup_button.setFixedHeight(32)
        self._backup_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DialogSaveButton))
        self._backup_button.clicked.connect(self.delivery_backup_requested.emit)
        self._recovery_button = QPushButton()
        self._recovery_button.setObjectName("BtnSecondary")
        self._recovery_button.setFixedSize(32, 32)
        self._recovery_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DirOpenIcon))
        self._recovery_button.setToolTip("管理投递库备份与恢复")
        self._recovery_button.setAccessibleName("管理投递库备份与恢复")
        self._recovery_button.clicked.connect(self.delivery_recovery_requested.emit)
        delivery_actions = QHBoxLayout()
        delivery_actions.setContentsMargins(0, 0, 0, 0)
        delivery_actions.setSpacing(6)
        delivery_actions.addStretch(1)
        delivery_actions.addWidget(self._backup_button)
        delivery_actions.addWidget(self._recovery_button)
        summary_row.addLayout(delivery_actions, 2, 1)
        summary_row.setColumnStretch(1, 1)
        root.addLayout(summary_row)

        self._event_table = QTableWidget(0, 7)
        self._event_table.setObjectName("DataTable")
        self._event_table.setHorizontalHeaderLabels(["触发时间", "类别", "级别", "状态", "通知", "指标", "工单"])
        self._event_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._event_table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._event_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._event_table.verticalHeader().setVisible(False)
        self._event_table.verticalHeader().setDefaultSectionSize(24)
        header = self._event_table.horizontalHeader()
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for column in (0, 2, 3, 4, 5, 6):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        self._event_table.itemSelectionChanged.connect(self._sync_action_state)
        root.addWidget(self._event_table, 1)

        disposition = QGridLayout()
        disposition.setHorizontalSpacing(7)
        disposition.setVerticalSpacing(5)
        self._status_filter = QComboBox()
        self._status_filter.setObjectName("RuntimeGuardAlertStatusFilter")
        for label, value in (
            ("全部状态", ""),
            ("待确认", "待确认"),
            ("处理中", "处理中"),
            ("已恢复", "已恢复"),
        ):
            self._status_filter.addItem(label, userData=value)
        self._status_filter.currentIndexChanged.connect(self._apply_filter)
        disposition.addWidget(self._status_filter, 0, 0)
        self._note_edit = QLineEdit()
        self._note_edit.setObjectName("RuntimeGuardDispositionNote")
        self._note_edit.setPlaceholderText("处置备注（可选）")
        disposition.addWidget(self._note_edit, 0, 1, 1, 4)
        disposition.addWidget(self._save_button, 0, 5)
        self._ack_button = QPushButton("批量确认")
        self._ack_button.setObjectName("BtnSecondary")
        self._ack_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DialogApplyButton))
        self._ack_button.clicked.connect(self._emit_acknowledge)
        disposition.addWidget(self._ack_button, 1, 2)
        self._recover_button = QPushButton("批量恢复")
        self._recover_button.setObjectName("BtnSecondary")
        self._recover_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DialogResetButton))
        self._recover_button.clicked.connect(self._emit_recover)
        disposition.addWidget(self._recover_button, 1, 3)
        self._retry_button = QPushButton("重试通知")
        self._retry_button.setObjectName("BtnSecondary")
        self._retry_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_BrowserReload))
        self._retry_button.clicked.connect(self._emit_retry)
        disposition.addWidget(self._retry_button, 1, 4)
        self._audit_button = QPushButton("导出审计")
        self._audit_button.setObjectName("BtnSecondary")
        self._audit_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DialogSaveButton))
        self._audit_button.clicked.connect(
            lambda: self.audit_export_requested.emit(str(self._status_filter.currentData() or ""))
        )
        disposition.addWidget(self._audit_button, 1, 5)
        disposition.setColumnStretch(1, 1)
        root.addLayout(disposition)
        self._sync_action_state()

    def set_policy(self, policy: RuntimeGuardAlertPolicy) -> None:
        for key, value in policy.to_config_values().items():
            self._controls[key].setValue(value)
        self._policy_status.setText("策略参数来自统一配置")

    def policy_values(self) -> dict[str, int | float]:
        values: dict[str, int | float] = {}
        for key, control in self._controls.items():
            values[key] = control.value()
        return values

    def set_policy_status(self, message: str, *, error: bool = False) -> None:
        self._policy_status.setText(message)
        self._save_button.setToolTip(message)
        self._policy_status.setObjectName("StatusErrorLabel" if error else "StatusSuccessLabel")
        self._policy_status.style().unpolish(self._policy_status)
        self._policy_status.style().polish(self._policy_status)

    def set_alert_summary(self, summary: Mapping[str, Any]) -> None:
        self._lifecycle_summary.setText(
            "告警 {total} · 待确认 {pending} · 处理中 {processing} · 已恢复 {recovered}".format(
                total=int(summary.get("total_count", 0) or 0),
                pending=int(summary.get("pending_count", 0) or 0),
                processing=int(summary.get("processing_count", 0) or 0),
                recovered=int(summary.get("recovered_count", 0) or 0),
            )
        )
        self._delivery_summary.setText(
            "送达 {rate:.1f}% · 死信 {dead} · SLA {sla:.1f}%".format(
                rate=float(summary.get("notification_delivery_rate_pct", 0.0) or 0.0),
                dead=int(summary.get("notification_dead_letter_count", 0) or 0),
                sla=float(summary.get("delivery_sla_breach_rate_pct", 0.0) or 0.0),
            )
        )
        average_ack = summary.get("average_acknowledge_minutes")
        average_recovery = summary.get("average_recovery_minutes")
        self._lifecycle_summary.setToolTip(
            "确认率 {ack:.1f}% · 恢复率 {recovery:.1f}% · 平均确认 {ack_time} · "
            "平均恢复 {recovery_time}".format(
                ack=float(summary.get("acknowledgement_rate_pct", 0.0) or 0.0),
                recovery=float(summary.get("recovery_rate_pct", 0.0) or 0.0),
                ack_time="-" if average_ack is None else f"{float(average_ack):.1f} 分钟",
                recovery_time=("-" if average_recovery is None else f"{float(average_recovery):.1f} 分钟"),
            )
        )
        self._delivery_summary.setToolTip(
            "后台受理率 {submission:.1f}% · 发送中 {pending} · 失败 {failed} · "
            "部分失败 {partial} · 重试耗尽 {exhausted} · 平均耗时 {average:.1f} ms · "
            "P95 {p95:.1f} ms".format(
                submission=float(summary.get("notification_submission_rate_pct", 0.0) or 0.0),
                partial=int(summary.get("notification_partial_failure_count", 0) or 0),
                pending=int(summary.get("notification_pending_count", 0) or 0),
                failed=int(summary.get("notification_failed_count", 0) or 0),
                exhausted=int(summary.get("notification_exhausted_count", 0) or 0),
                average=float(summary.get("delivery_average_latency_ms", 0.0) or 0.0),
                p95=float(summary.get("delivery_p95_latency_ms", 0.0) or 0.0),
            )
        )

    def set_notification_health(
        self,
        health: Mapping[str, Any] | None = None,
        *,
        running: bool = False,
    ) -> None:
        if running:
            self._notification_health.setText("通道状态：检测中")
            self._notification_health.setObjectName("StatusWarningLabel")
            self._probe_button.setEnabled(False)
            self._refresh_health_style()
            return
        self._probe_button.setEnabled(True)
        if not health:
            self._notification_health.setText("通道状态：未检测")
            self._notification_health.setObjectName("MutedText")
            self._refresh_health_style()
            return
        status = str(health.get("status", "error") or "error")
        enabled = int(health.get("enabled_count", 0) or 0)
        healthy = int(health.get("healthy_count", 0) or 0)
        checked_at = str(health.get("checked_at", "") or "")
        labels = {
            "healthy": (f"通道状态：{healthy}/{enabled} 正常", "StatusSuccessLabel"),
            "degraded": (f"通道状态：{healthy}/{enabled} 正常", "StatusWarningLabel"),
            "disabled": ("通道状态：全部禁用", "StatusWarningLabel"),
            "error": ("通道状态：检测失败", "StatusErrorLabel"),
        }
        text, object_name = labels.get(status, labels["error"])
        self._notification_health.setText(text)
        self._notification_health.setObjectName(object_name)
        channel_names = {"wxwork": "企业微信", "dingtalk": "钉钉", "smtp": "邮件"}
        channel_states = {True: "正常", False: "失败", None: "已禁用"}
        details = [
            f"{channel_names.get(name, name)}：{channel_states.get(value, '未知')}"
            for name, value in dict(health.get("channels", {}) or {}).items()
        ]
        if checked_at:
            details.append(f"检测时间：{checked_at}")
        error = str(health.get("error", "") or "")
        if error:
            details.append(f"错误：{error}")
        self._notification_health.setToolTip("\n".join(details))
        self._refresh_health_style()

    @staticmethod
    def _format_bytes(value: object) -> str:
        try:
            size = max(float(value or 0.0), 0.0)
        except (TypeError, ValueError, OverflowError):
            size = 0.0
        if size >= 1024.0 * 1024.0:
            return f"{size / (1024.0 * 1024.0):.1f} MB"
        if size >= 1024.0:
            return f"{size / 1024.0:.1f} KB"
        return f"{size:.0f} B"

    def set_delivery_store_health(
        self,
        health: Mapping[str, Any] | None = None,
        *,
        running: bool = False,
    ) -> None:
        if running:
            self._delivery_store_health.setText("投递库：维护中")
            self._delivery_store_health.setObjectName("StatusWarningLabel")
            self._backup_button.setEnabled(False)
            self._refresh_delivery_store_style()
            return
        self._backup_button.setEnabled(True)
        if not health:
            self._delivery_store_health.setText("投递库：未检测")
            self._delivery_store_health.setObjectName("MutedText")
            self._delivery_store_health.setToolTip("")
            self._refresh_delivery_store_style()
            return
        status = str(health.get("status", "error") or "error")
        labels = {
            "healthy": ("健康", "StatusSuccessLabel"),
            "recovered": ("已恢复", "StatusWarningLabel"),
            "error": ("异常", "StatusErrorLabel"),
        }
        status_text, object_name = labels.get(status, labels["error"])
        db_size = self._format_bytes(health.get("database_size_bytes", 0))
        wal_size = self._format_bytes(health.get("wal_size_bytes", 0))
        backup_count = int(health.get("backup_count", 0) or 0)
        self._delivery_store_health.setText(f"投递库：{status_text} · {db_size} · WAL {wal_size} · 备份 {backup_count}")
        self._delivery_store_health.setObjectName(object_name)
        self._delivery_store_health.setToolTip(
            "Schema {schema}/{supported} · 完整性 {integrity} · 投递 {delivery} · "
            "通道明细 {channel}\n最后备份：{backup_at}\n最后检查点：{checkpoint}\n"
            "最后整理：{vacuum}\n最后恢复：{recovery}\n数据库：{path}\n{error}".format(
                schema=int(health.get("schema_version", 0) or 0),
                supported=int(health.get("supported_schema_version", 0) or 0),
                integrity=str(health.get("integrity", "") or "-"),
                delivery=int(health.get("delivery_count", 0) or 0),
                channel=int(health.get("channel_count", 0) or 0),
                backup_at=str(health.get("last_backup_at", "") or "-"),
                checkpoint=str(health.get("last_checkpoint_at", "") or "-"),
                vacuum=str(health.get("last_vacuum_at", "") or "-"),
                recovery=(
                    f"{health.get('last_recovery_action', '') or '-'} " f"{health.get('last_recovery_at', '') or ''}"
                ).strip(),
                path=str(health.get("database_path", "") or "-"),
                error=str(health.get("error", "") or health.get("last_recovery_error", "") or ""),
            ).strip()
        )
        self._refresh_delivery_store_style()

    def _refresh_delivery_store_style(self) -> None:
        style = self._delivery_store_health.style()
        style.unpolish(self._delivery_store_health)
        style.polish(self._delivery_store_health)

    def _refresh_health_style(self) -> None:
        self._notification_health.style().unpolish(self._notification_health)
        self._notification_health.style().polish(self._notification_health)

    def set_events(self, events: Iterable[object]) -> None:
        self._all_events = list(events)
        self._apply_filter()

    def _apply_filter(self, _index: int = -1) -> None:
        selected_ids = set(self.selected_event_ids())
        status_filter = str(self._status_filter.currentData() or "")
        rows = [
            event
            for event in self._all_events
            if not status_filter or str(getattr(event, "status", "待确认") or "待确认") == status_filter
        ]
        self._events_by_id = {str(getattr(event, "event_id", "") or ""): event for event in rows}
        self._event_table.setRowCount(len(rows))
        selected_rows: list[int] = []
        for row, event in enumerate(rows):
            event_id = str(getattr(event, "event_id", "") or "")
            status = str(getattr(event, "status", "待确认") or "待确认")
            notification_sent = bool(getattr(event, "notification_sent", False))
            notification_dead_letter = bool(getattr(event, "notification_dead_letter", False))
            notification_pending = bool(getattr(event, "notification_pending", False))
            channel_results = dict(getattr(event, "notification_channel_results", {}) or {})
            channel_attempts = dict(getattr(event, "notification_channel_attempts", {}) or {})
            attempt_count = int(getattr(event, "notification_attempt_count", 0) or 0)
            if notification_dead_letter:
                notification_text = "死信"
            elif notification_pending:
                notification_text = "发送中"
            elif notification_sent:
                notification_text = "全部送达"
            elif any(value is True for value in channel_results.values()):
                notification_text = "部分失败"
            elif channel_results:
                notification_text = f"发送失败({attempt_count})"
            else:
                notification_text = "未配置"
            values = [
                str(getattr(event, "created_at", "") or ""),
                str(getattr(event, "category", "") or ""),
                str(getattr(event, "severity", "") or ""),
                status,
                notification_text,
                f"{float(getattr(event, 'metric_value', 0.0) or 0.0):.1f}",
                str(getattr(event, "ticket_id", "") or "-"),
            ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if column == 0:
                    item.setData(Qt.ItemDataRole.UserRole, event_id)
                if column == 3:
                    if status == "已恢复":
                        item.setForeground(QColor("#22C55E"))
                    elif status == "处理中":
                        item.setForeground(QColor("#F59E0B"))
                if column == 4 and not notification_sent:
                    if notification_dead_letter:
                        item.setForeground(QColor("#EF4444"))
                    elif notification_pending:
                        item.setForeground(QColor("#3B82F6"))
                    elif any(value is True for value in channel_results.values()):
                        item.setForeground(QColor("#F59E0B"))
                    else:
                        item.setForeground(QColor("#EF4444"))
                    channel_names = {
                        "wxwork": "企业微信",
                        "dingtalk": "钉钉",
                        "smtp": "邮件",
                        "custom": "自定义发送器",
                    }
                    channel_states = {True: "成功", False: "失败", None: "禁用"}
                    details = [
                        f"{channel_names.get(name, name)}："
                        f"{channel_states.get(value, '未知')} / "
                        f"尝试 {int(channel_attempts.get(name, 0) or 0)} 次"
                        for name, value in channel_results.items()
                    ]
                    error = str(getattr(event, "notification_error", "") or "")
                    if error:
                        details.append(error)
                    if notification_dead_letter:
                        dead_at = str(getattr(event, "notification_dead_letter_at", "") or "")
                        escalation_ticket = str(
                            getattr(
                                event,
                                "notification_escalation_ticket_id",
                                "",
                            )
                            or ""
                        )
                        dead_cycle = int(getattr(event, "notification_dead_letter_cycle", 0) or 0)
                        escalation_level = int(getattr(event, "notification_escalation_level", 0) or 0)
                        escalation_assignee = str(
                            getattr(
                                event,
                                "notification_escalation_assignee",
                                "",
                            )
                            or ""
                        )
                        details.append(f"死信时间：{dead_at or '-'}")
                        details.append(f"死信周期：{dead_cycle or '-'}")
                        details.append(f"升级工单：{escalation_ticket or '-'}")
                        details.append(f"升级路由：L{escalation_level or '-'} / " f"{escalation_assignee or '-'}")
                    item.setToolTip("\n".join(details))
                self._event_table.setItem(row, column, item)
            if event_id in selected_ids:
                selected_rows.append(row)
        for row in selected_rows:
            self._event_table.selectRow(row)
        self._sync_action_state()

    def selected_event_id(self) -> str:
        event_ids = self.selected_event_ids()
        return event_ids[0] if event_ids else ""

    def selected_event_ids(self) -> list[str]:
        rows = sorted(index.row() for index in self._event_table.selectionModel().selectedRows())
        event_ids: list[str] = []
        for row in rows:
            item = self._event_table.item(row, 0)
            event_id = str(item.data(Qt.ItemDataRole.UserRole) or "") if item else ""
            if event_id:
                event_ids.append(event_id)
        return event_ids

    def _selected_status(self) -> str:
        event = self._events_by_id.get(self.selected_event_id())
        return str(getattr(event, "status", "待确认") or "待确认") if event else ""

    def _sync_action_state(self) -> None:
        events = [self._events_by_id.get(event_id) for event_id in self.selected_event_ids()]
        events = [event for event in events if event is not None]
        selected = bool(events)
        active = selected and all(str(getattr(event, "status", "待确认") or "待确认") != "已恢复" for event in events)
        self._ack_button.setEnabled(active)
        self._recover_button.setEnabled(active)
        self._retry_button.setEnabled(
            selected
            and any(
                not bool(getattr(event, "notification_sent", False))
                and not bool(getattr(event, "notification_pending", False))
                for event in events
            )
        )
        self._retry_button.setText(
            "重投死信" if any(bool(getattr(event, "notification_dead_letter", False)) for event in events) else "重试通知"
        )

    def _emit_acknowledge(self) -> None:
        event_ids = self.selected_event_ids()
        if event_ids:
            self.acknowledge_requested.emit(event_ids, self._note_edit.text().strip())

    def _emit_recover(self) -> None:
        event_ids = self.selected_event_ids()
        if event_ids:
            self.recover_requested.emit(event_ids, self._note_edit.text().strip())

    def _emit_retry(self) -> None:
        event_ids = [
            event_id
            for event_id in self.selected_event_ids()
            if not bool(getattr(self._events_by_id.get(event_id), "notification_sent", False))
            and not bool(getattr(self._events_by_id.get(event_id), "notification_pending", False))
        ]
        if event_ids:
            self.retry_notification_requested.emit(event_ids)

    def clear_disposition_note(self) -> None:
        self._note_edit.clear()


__all__ = ["RuntimeGuardAlertPanel"]
