#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""长期运行守护中心页面。"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStyle,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.widgets.gui_defaults import get_gui_default, get_gui_int_default
from yolov8.gui.widgets.runtime_guard_page_helpers import (
    RuntimeGuardSnapshot,
    build_runtime_guard_snapshot_text,
    collect_runtime_guard_snapshot,
    format_duration,
)
from yolov8.gui.widgets.runtime_guard_trend import (
    RuntimeGuardTrendPanel,
    coerce_optional_metric,
    coerce_record_flag,
)
from yolov8.gui.widgets.runtime_guard_delivery_trend import (
    RuntimeGuardDeliveryTrendPanel,
)
from yolov8.gui.widgets.operation_status import (
    STATUS_ERROR,
    STATUS_SUCCESS,
    STATUS_WARNING,
    set_status_label,
)
from yolov8.gui.widgets.runtime_guard_alert_panel import RuntimeGuardAlertPanel
from yolov8.gui.widgets.runtime_guard_delivery_recovery_dialog import (
    RuntimeGuardDeliveryRecoveryDialog,
)
from yolov8.gui.widgets.runtime_guard_notification_worker import (
    RuntimeGuardDeliveryMaintenanceThread,
    RuntimeGuardNotificationProbeThread,
)
from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.gui.widgets.yolo_support_panel import (
    create_yolo_support_panel,
    populate_yolo_support_panel,
)
from yolov8.utils.ops_feature_hub import (
    bulk_update_runtime_guard_alert_events,
    export_runtime_guard_alert_audit,
    export_stability_samples_csv,
    generate_stability_period_report,
    link_runtime_guard_alerts,
    list_runtime_guard_alert_events,
    list_runtime_guard_notification_deliveries,
    list_stability_inspections,
    list_stability_period_reports,
    list_stability_samples,
    record_stability_sample,
    requeue_runtime_guard_notification_dead_letter,
    retry_pending_runtime_guard_notifications,
    run_stability_inspection,
    retry_runtime_guard_alert_notification,
    summarize_runtime_guard_alerts,
)
from yolov8.utils.runtime_guard_alert_policy import (
    RuntimeGuardAlertPolicy,
    save_runtime_guard_alert_policy,
)
from yolov8.utils.yolo_family_adapter import build_model_profile


logger = logging.getLogger(__name__)


def _normalize_history_windows(value) -> list[tuple[str, int]]:
    windows: list[tuple[str, int]] = []
    if not isinstance(value, (list, tuple)):
        raise TypeError("runtime_guard.history_windows must be a list")
    for item in value:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label", "") or "").strip()
        try:
            hours = max(int(item.get("hours", 0) or 0), 0)
        except (TypeError, ValueError, OverflowError):
            continue
        if label:
            windows.append((label, hours))
    if not windows:
        raise ValueError("runtime_guard.history_windows has no valid options")
    return windows


class _GuardCard(QFrame):
    """运行守护指标卡。"""

    def __init__(self, title: str, value_object_name: str, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("GuardCard")
        self.setMinimumWidth(0)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(6)

        title_label = QLabel(title)
        title_label.setObjectName("MutedText")
        layout.addWidget(title_label)

        self.value_label = QLabel("--")
        self.value_label.setObjectName(value_object_name)
        layout.addWidget(self.value_label)

        self.detail_label = QLabel("")
        self.detail_label.setWordWrap(True)
        self.detail_label.setMinimumWidth(0)
        self.detail_label.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Preferred,
        )
        self.detail_label.setObjectName("MutedText")
        layout.addWidget(self.detail_label)

    def set_value(self, value: str, detail: str = "", state: str = "neutral") -> None:
        self.value_label.setText(value)
        self.detail_label.setText(detail)
        self.detail_label.setToolTip(detail)
        if self.property("state") != state:
            self.setProperty("state", state)
            style = self.style()
            style.unpolish(self)
            style.polish(self)
            self.update()


class RuntimeGuardPage(QWidget):
    """集中查看 GUI 长时间运行稳定性、Qt 生命周期和诊断报告。"""

    def __init__(self, parent=None, project_root: Path | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("RuntimeGuardPage")
        self._project_root = project_root
        self._config = GUIConfigManager()
        self._started_at = time.time()
        self._latest_fps = 0.0
        self._last_report_path = ""
        self._last_snapshot: RuntimeGuardSnapshot | None = None
        self._sample_limit = get_gui_int_default("runtime_guard.max_display_samples")
        self._guard_event_limit = get_gui_int_default("runtime_guard.max_guard_events")
        self._alert_event_query_limit = get_gui_int_default("runtime_guard.alert_event_query_limit")
        self._alert_audit_export_limit = get_gui_int_default("runtime_guard.alert_audit_export_limit")
        self._delivery_display_limit = get_gui_int_default("runtime_guard.notification_delivery_display_limit")
        self._history_query_limit = get_gui_int_default("runtime_guard.history_query_limit")
        self._history_export_limit = get_gui_int_default("runtime_guard.export_max_samples")
        self._history_default_hours = get_gui_int_default("runtime_guard.history_default_hours")
        self._history_windows = _normalize_history_windows(get_gui_default("runtime_guard.history_windows"))
        self._visible_samples = []
        self._last_export_path = ""
        self._notification_health_snapshot: dict = {}
        self._delivery_store_health_snapshot: dict = {}
        self._notification_probe_thread: RuntimeGuardNotificationProbeThread | None = None
        self._delivery_maintenance_thread: RuntimeGuardDeliveryMaintenanceThread | None = None
        self._delivery_maintenance_force_backup = False
        self._delivery_recovery_dialog: RuntimeGuardDeliveryRecoveryDialog | None = None
        self._build_ui()

        self._refresh_timer = QTimer(self)
        self._refresh_timer.setInterval(get_gui_int_default("runtime_guard.refresh_interval_ms"))
        self._refresh_timer.timeout.connect(self._refresh)
        self._refresh_timer.start()

        self._sample_timer = QTimer(self)
        self._sample_timer.setInterval(get_gui_int_default("runtime_guard.sample_interval_ms"))
        self._sample_timer.timeout.connect(self._record_auto_sample)
        self._sample_timer.start()

        self._notification_maintenance_timer = QTimer(self)
        self._notification_maintenance_timer.setInterval(
            get_gui_int_default("runtime_guard.notification_maintenance_interval_ms")
        )
        self._notification_maintenance_timer.timeout.connect(self._run_notification_maintenance)
        self._notification_maintenance_timer.start()

        self._delivery_maintenance_timer = QTimer(self)
        self._delivery_maintenance_timer.setInterval(
            get_gui_int_default("runtime_guard.notification_delivery_maintenance_interval_ms")
        )
        self._delivery_maintenance_timer.timeout.connect(self._run_delivery_store_maintenance)
        self._delivery_maintenance_timer.start()

        QTimer.singleShot(100, self._refresh)
        QTimer.singleShot(
            get_gui_int_default("runtime_guard.notification_delivery_initial_maintenance_delay_ms"),
            self._run_delivery_store_maintenance,
        )

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        header = QVBoxLayout()
        header.setSpacing(8)
        title_box = QVBoxLayout()
        title = QLabel("长期运行守护中心")
        title.setObjectName("GuardTitle")
        title_box.addWidget(title)
        subtitle = QLabel("持续观察 GUI 运行时长、内存、显存、FPS、线程、定时器、托盘和异常提醒，并生成中文稳定性报告。")
        subtitle.setObjectName("MutedText")
        subtitle.setWordWrap(True)
        subtitle.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        title_box.addWidget(subtitle)
        header.addLayout(title_box)

        actions = [
            ("刷新快照", "BtnPrimary", self._refresh),
            ("记录一次采样", "BtnSecondary", self._record_manual_sample),
            ("执行稳定性巡检", "BtnSecondary", self._run_inspection),
            ("联动告警工单", "BtnSecondary", self._link_guard_alerts),
            ("生成日报", "BtnSecondary", lambda: self._generate_period_report("daily")),
            ("生成周报", "BtnSecondary", lambda: self._generate_period_report("weekly")),
            ("打开最近报告", "BtnSecondary", self._open_last_report),
        ]
        action_grid = QGridLayout()
        action_grid.setHorizontalSpacing(8)
        action_grid.setVerticalSpacing(6)
        for index, (text, object_name, callback) in enumerate(actions):
            btn = QPushButton(text)
            btn.setObjectName(object_name)
            btn.clicked.connect(callback)
            action_grid.addWidget(btn, index // 4, index % 4)
        header.addLayout(action_grid)
        root.addLayout(header)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        self._uptime_card = _GuardCard("运行时长", "MetricValue")
        self._memory_card = _GuardCard("内存 / CPU", "MetricValueGreen")
        self._gpu_card = _GuardCard("显卡状态", "MetricValue")
        self._fps_card = _GuardCard("实时 FPS", "MetricValueWarn")
        self._qt_card = _GuardCard("线程 / 定时器", "MetricValue")
        self._report_card = _GuardCard("最近报告", "MetricValueGreen")
        for index, card in enumerate(
            [
                self._uptime_card,
                self._memory_card,
                self._gpu_card,
                self._fps_card,
                self._qt_card,
                self._report_card,
            ]
        ):
            grid.addWidget(card, index // 3, index % 3)
        self._pressure_card = _GuardCard("推理保护", "MetricValueWarn")
        grid.addWidget(self._pressure_card, 2, 0, 1, 3)
        root.addLayout(grid)

        self._history_tabs = QTabWidget()
        self._history_tabs.setObjectName("RuntimeGuardHistoryTabs")
        self._history_tabs.setMinimumHeight(get_gui_int_default("runtime_guard.history_min_height"))

        history_tools = QWidget(self._history_tabs)
        history_tools.setObjectName("RuntimeGuardHistoryTools")
        history_tools_layout = QHBoxLayout(history_tools)
        history_tools_layout.setContentsMargins(0, 0, 0, 0)
        history_tools_layout.setSpacing(6)
        self._history_window_combo = QComboBox(history_tools)
        self._history_window_combo.setObjectName("RuntimeGuardHistoryWindow")
        self._history_window_combo.setToolTip("筛选资源趋势和采样明细的时间范围")
        for label, hours in self._history_windows:
            self._history_window_combo.addItem(label, userData=hours)
        default_index = self._history_window_combo.findData(self._history_default_hours)
        self._history_window_combo.setCurrentIndex(max(default_index, 0))
        self._history_window_combo.currentIndexChanged.connect(self._on_history_window_changed)
        history_tools_layout.addWidget(self._history_window_combo)

        self._history_export_btn = QPushButton("导出 CSV", history_tools)
        self._history_export_btn.setObjectName("BtnSecondary")
        self._history_export_btn.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DialogSaveButton))
        self._history_export_btn.setToolTip("导出当前时间范围内的全部稳定性样本")
        self._history_export_btn.clicked.connect(self._export_history_csv)
        history_tools_layout.addWidget(self._history_export_btn)

        self._history_open_export_btn = QPushButton(history_tools)
        self._history_open_export_btn.setObjectName("BtnSecondary")
        self._history_open_export_btn.setFixedSize(32, 32)
        self._history_open_export_btn.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DirOpenIcon))
        self._history_open_export_btn.setToolTip("打开最近一次 CSV 导出目录")
        self._history_open_export_btn.clicked.connect(self._open_export_directory)
        history_tools_layout.addWidget(self._history_open_export_btn)
        self._history_tabs.setCornerWidget(
            history_tools,
            Qt.Corner.TopRightCorner,
        )

        self._trend_panel = RuntimeGuardTrendPanel(self._history_tabs)
        self._history_tabs.addTab(self._trend_panel, "资源趋势")

        self._sample_table = QTableWidget(0, 8)
        self._sample_table.setObjectName("DataTable")
        self._sample_table.setHorizontalHeaderLabels(["采样时间", "内存(MB)", "CPU", "GPU / 温度", "FPS", "线程", "保护", "风险"])
        self._sample_table.verticalHeader().setVisible(False)
        self._sample_table.setAlternatingRowColors(True)
        self._sample_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._history_tabs.addTab(self._sample_table, "采样明细")

        self._alert_panel = RuntimeGuardAlertPanel()
        self._alert_panel.setMinimumHeight(get_gui_int_default("runtime_guard.alert_content_min_height"))
        self._alert_panel.set_policy(RuntimeGuardAlertPolicy.from_config(self._config))
        self._alert_panel.save_requested.connect(self._save_alert_policy)
        self._alert_panel.acknowledge_requested.connect(
            lambda event_ids, note: self._update_alert_events(
                event_ids,
                "acknowledge",
                note,
            )
        )
        self._alert_panel.recover_requested.connect(
            lambda event_ids, note: self._update_alert_events(
                event_ids,
                "recover",
                note,
            )
        )
        self._alert_panel.retry_notification_requested.connect(self._retry_alert_notifications)
        self._alert_panel.audit_export_requested.connect(self._export_alert_audit)
        self._alert_panel.health_probe_requested.connect(self._probe_notification_channels)
        self._alert_panel.delivery_backup_requested.connect(
            lambda: self._run_delivery_store_maintenance(force_backup=True)
        )
        self._alert_panel.delivery_recovery_requested.connect(self._open_delivery_recovery_center)
        self._alert_scroll = QScrollArea(self._history_tabs)
        self._alert_scroll.setObjectName("RuntimeGuardAlertScroll")
        self._alert_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._alert_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._alert_scroll.setWidgetResizable(True)
        self._alert_scroll.setWidget(self._alert_panel)
        self._history_tabs.addTab(self._alert_scroll, "告警处置")

        self._delivery_trend_panel = RuntimeGuardDeliveryTrendPanel(self._history_tabs)
        self._history_tabs.addTab(self._delivery_trend_panel, "通知 SLA")

        self._detail_text = QTextEdit()
        self._detail_text.setObjectName("CodeDisplay")
        self._detail_text.setReadOnly(True)
        self._history_tabs.addTab(self._detail_text, "诊断详情")
        support_panel = create_yolo_support_panel(
            self,
            self._refresh_support_panel,
            title="YOLO 支持矩阵",
            button_text="刷新支持矩阵",
            summary_text="正在读取运行守护链当前模型的家族与任务能力...",
        )
        self._history_tabs.addTab(support_panel, "支持矩阵")
        root.addWidget(self._history_tabs, 3)

        self._status_lbl = QLabel("等待运行守护快照刷新。")
        self._status_lbl.setObjectName("MutedText")
        root.addWidget(self._status_lbl)

    def _set_status(self, message: str, object_name: str = "MutedText") -> None:
        set_status_label(self._status_lbl, message, object_name)

    def _show_status_warning(self, message: str) -> None:
        self._set_status(message, STATUS_WARNING)
        ToastNotification.show_message(message, level="WARN")

    def _show_status_error(self, message: str) -> None:
        self._set_status(message, STATUS_ERROR)
        ToastNotification.show_message(message, level="ERROR")

    def _refresh(self) -> None:
        snapshot = collect_runtime_guard_snapshot(
            app_started_at=self._started_at,
            fps=self._latest_fps,
            config=self._config,
        )
        self._last_snapshot = snapshot
        samples = self._query_history_samples()
        inspections = list_stability_inspections(project_root=self._project_root)
        reports = list_stability_period_reports(project_root=self._project_root)
        guard_events = list_runtime_guard_alert_events(
            project_root=self._project_root,
            limit=self._alert_event_query_limit,
        )
        alert_summary = summarize_runtime_guard_alerts(
            project_root=self._project_root,
            config=self._config,
        )
        deliveries = list_runtime_guard_notification_deliveries(
            project_root=self._project_root,
            limit=self._delivery_display_limit,
            config=self._config,
        )
        if reports:
            self._last_report_path = reports[0].report_path

        self._uptime_card.set_value(
            format_duration(snapshot.uptime_s),
            f"顶层窗口 {snapshot.top_level_windows} 个，Qt 控件 {snapshot.qt_widget_count} 个",
        )
        self._memory_card.set_value(
            f"{snapshot.memory_mb:.1f} MB",
            f"CPU {snapshot.cpu_percent:.1f}%",
            "warning" if snapshot.inference_memory_alert_active else "normal",
        )
        gpu_value = (
            f"{snapshot.gpu_memory_pct:.1f}%"
            if snapshot.gpu_memory_pct is not None
            else "CUDA"
            if snapshot.has_gpu_metrics
            else "不可用"
        )
        gpu_detail_parts = []
        if snapshot.gpu_temperature_c is not None:
            gpu_detail_parts.append(f"{snapshot.gpu_temperature_c:.1f}°C")
        if snapshot.gpu_provider != "unavailable":
            scope = "整卡" if snapshot.gpu_memory_scope == "device" else "当前进程"
            gpu_detail_parts.append(f"{snapshot.gpu_provider} / {scope}")
        if snapshot.hardware_watchdog_running:
            gpu_detail_parts.append(f"温控 {snapshot.thermal_state}")
        thermal_state = (
            "critical"
            if snapshot.thermal_state in {"red", "critical"}
            else "warning"
            if snapshot.thermal_state == "yellow"
            else "normal"
        )
        self._gpu_card.set_value(
            gpu_value,
            " · ".join(gpu_detail_parts) or snapshot.gpu_summary,
            thermal_state if snapshot.has_gpu_metrics else "neutral",
        )
        self._fps_card.set_value(
            f"{snapshot.fps:.1f}",
            "来自实时推理统计；未开始推理时显示 0",
        )
        self._qt_card.set_value(
            f"{snapshot.running_qthread_count}/{snapshot.qthread_count}",
            f"QThread 运行中 / 总数；QTimer {snapshot.active_qtimer_count}/{snapshot.qtimer_count}",
        )
        latest_report = reports[0] if reports else None
        self._report_card.set_value(
            latest_report.period if latest_report else "暂无",
            latest_report.report_path if latest_report else "点击生成日报或周报",
        )
        if snapshot.inference_degraded:
            pressure_value = "分辨率降级"
            pressure_state = "critical"
        elif snapshot.inference_memory_alert_active:
            pressure_value = "内存压力"
            pressure_state = "warning"
        elif snapshot.inference_gateway_available:
            pressure_value = "保护正常"
            pressure_state = "normal"
        else:
            pressure_value = "等待推理"
            pressure_state = "neutral"
        pressure_detail = (
            f"周期 {snapshot.inference_pressure_episode_id or '-'} · "
            f"缓存清理 {snapshot.inference_cleanup_count}/"
            f"{snapshot.inference_cleanup_attempt_count} 次成功 · "
            f"GPU {snapshot.gpu_provider}"
        )
        self._pressure_card.set_value(pressure_value, pressure_detail, pressure_state)

        self._apply_history_samples(samples)
        self._alert_panel.set_events(guard_events)
        self._alert_panel.set_alert_summary(alert_summary)
        self._alert_panel.set_notification_health(self._notification_health_snapshot or None)
        self._alert_panel.set_delivery_store_health(self._delivery_store_health_snapshot or None)
        self._delivery_trend_panel.set_deliveries(
            deliveries,
            limit=self._delivery_display_limit,
        )
        self._refresh_support_panel()
        self._detail_text.setPlainText(self._build_detail_text(snapshot, inspections, reports, guard_events))
        self._set_status(f"运行守护快照已刷新：{snapshot.checked_at}，状态：{snapshot.status_text}")

    def _refresh_support_panel(self) -> None:
        profile = build_model_profile(
            self._config.get_model_path(),
            config=self._config,
        )
        populate_yolo_support_panel(
            getattr(self, "_support_table", None),
            getattr(self, "_support_summary_lbl", None),
            config=self._config,
            current_profile=profile,
            summary_prefix="当前运行守护链已纳入",
        )

    def _history_bounds(self) -> tuple[datetime | None, datetime | None]:
        hours = int(self._history_window_combo.currentData() or 0)
        if hours <= 0:
            return None, None
        end_at = datetime.now()
        return end_at - timedelta(hours=hours), end_at

    def _query_history_samples(self):
        start_at, end_at = self._history_bounds()
        return list_stability_samples(
            project_root=self._project_root,
            start_at=start_at,
            end_at=end_at,
            limit=self._history_query_limit,
        )

    def _apply_history_samples(self, samples) -> None:
        self._visible_samples = list(samples)
        visible = self._visible_samples[: self._sample_limit]
        self._trend_panel.set_samples(visible, limit=self._sample_limit)
        self._populate_sample_table(visible)

    def _on_history_window_changed(self, _index: int) -> None:
        samples = self._query_history_samples()
        self._apply_history_samples(samples)
        self._set_status(
            f"历史范围已切换为{self._history_window_combo.currentText()}，" f"匹配 {len(samples)} 条采样",
            STATUS_SUCCESS,
        )

    def _export_history_csv(self) -> None:
        start_at, end_at = self._history_bounds()
        try:
            result = export_stability_samples_csv(
                project_root=self._project_root,
                start_at=start_at,
                end_at=end_at,
                limit=self._history_export_limit,
            )
        except Exception as exc:
            self._show_status_error(f"稳定性样本导出失败：{exc}")
            return
        self._last_export_path = str(result.get("csv_path", "") or "")
        sample_count = int(result.get("sample_count", 0) or 0)
        message = f"已导出 {sample_count} 条稳定性样本：{self._last_export_path}"
        self._set_status(message, STATUS_SUCCESS)
        ToastNotification.show_message(message, level="OK")

    def _open_export_directory(self) -> None:
        if not self._last_export_path:
            self._show_status_warning("暂无 CSV 导出记录，请先导出当前历史范围")
            return
        directory = Path(self._last_export_path).parent
        if not directory.is_dir():
            self._show_status_error(f"CSV 导出目录不存在：{directory}")
            return
        if QDesktopServices.openUrl(QUrl.fromLocalFile(str(directory))):
            message = f"已打开 CSV 导出目录：{directory}"
            self._set_status(message, STATUS_SUCCESS)
            ToastNotification.show_message(message, level="OK")
        else:
            self._show_status_error("打开 CSV 导出目录失败，请检查系统文件管理器")

    def _save_alert_policy(self, values: dict) -> None:
        try:
            policy = save_runtime_guard_alert_policy(self._config, values)
        except Exception as exc:
            message = f"运行守护告警策略保存失败：{exc}"
            self._alert_panel.set_policy_status(message, error=True)
            self._show_status_error(message)
            return
        self._alert_panel.set_policy(policy)
        message = "运行守护告警策略已保存并立即生效"
        self._alert_panel.set_policy_status(message)
        self._set_status(message, STATUS_SUCCESS)
        ToastNotification.show_message(message, level="OK")

    def _update_alert_events(
        self,
        event_ids: list[str],
        action: str,
        note: str,
    ) -> None:
        if not event_ids:
            self._show_status_warning("请至少选择一条运行守护告警")
            return
        try:
            events = bulk_update_runtime_guard_alert_events(
                event_ids,
                action=action,
                project_root=self._project_root,
                note=note,
            )
        except Exception as exc:
            self._show_status_error(f"运行守护告警状态更新失败：{exc}")
            return
        self._alert_panel.clear_disposition_note()
        self._refresh()
        message = f"已将 {len(events)} 条告警更新为{events[0].status}"
        self._set_status(message, STATUS_SUCCESS)
        ToastNotification.show_message(message, level="OK")

    def _update_alert_event(self, event_id: str, action: str, note: str) -> None:
        self._update_alert_events([event_id] if event_id else [], action, note)

    def _retry_alert_notifications(self, event_ids: list[str]) -> None:
        succeeded = 0
        pending = 0
        requeued = 0
        failures: list[str] = []
        event_map = {
            event.event_id: event
            for event in list_runtime_guard_alert_events(
                project_root=self._project_root,
            )
        }
        for event_id in event_ids:
            try:
                snapshot = event_map.get(event_id)
                if snapshot is not None and bool(getattr(snapshot, "notification_dead_letter", False)):
                    requeue_runtime_guard_notification_dead_letter(
                        event_id,
                        project_root=self._project_root,
                        config=self._config,
                    )
                    requeued += 1
                event = retry_runtime_guard_alert_notification(
                    event_id,
                    project_root=self._project_root,
                    config=self._config,
                )
                if bool(getattr(event, "notification_pending", False)):
                    pending += 1
                elif event.notification_sent:
                    succeeded += 1
                else:
                    failures.append(f"{event_id}: 通知仍未发送")
            except Exception as exc:
                failures.append(f"{event_id}: {exc}")
        self._refresh()
        if failures:
            message = f"通知重试完成：死信重投 {requeued}，已提交 {pending}，成功 {succeeded}，" f"失败 {len(failures)}"
            self._show_status_warning(message + "；" + "；".join(failures[:3]))
            return
        message = f"通知重试完成：死信重投 {requeued}，已提交 {pending}，" f"已送达 {succeeded}"
        self._set_status(message, STATUS_SUCCESS)
        ToastNotification.show_message(message, level="OK")

    def _run_notification_maintenance(self) -> None:
        try:
            result = retry_pending_runtime_guard_notifications(
                project_root=self._project_root,
                config=self._config,
            )
        except Exception as exc:
            self._set_status(f"通知自动重试检查失败：{exc}", STATUS_WARNING)
            return
        attempted = int(result.get("attempted_count", 0) or 0)
        if attempted <= 0:
            return
        succeeded = int(result.get("succeeded_count", 0) or 0)
        pending = int(result.get("pending_count", 0) or 0)
        failed = int(result.get("failed_count", 0) or 0)
        self._refresh()
        message = f"通知自动重试完成：尝试 {attempted}，已提交 {pending}，" f"已送达 {succeeded}，失败 {failed}"
        self._set_status(
            message,
            STATUS_WARNING if failed else STATUS_SUCCESS,
        )

    def _run_delivery_store_maintenance(self, force_backup: bool = False) -> None:
        thread = self._delivery_maintenance_thread
        if thread is not None and thread.isRunning():
            if force_backup:
                self._show_status_warning("投递库正在维护，请等待当前任务完成")
            return
        self._delivery_maintenance_force_backup = bool(force_backup)
        self._alert_panel.set_delivery_store_health(running=True)
        thread = RuntimeGuardDeliveryMaintenanceThread(
            self._config,
            project_root=self._project_root,
            force_backup=force_backup,
            parent=self,
        )
        self._delivery_maintenance_thread = thread
        thread.result_ready.connect(self._on_delivery_store_maintenance_done)
        thread.finished.connect(self._on_delivery_store_maintenance_finished)
        thread.start()

    def _on_delivery_store_maintenance_done(self, result: dict) -> None:
        self._delivery_store_health_snapshot = dict(result or {})
        self._alert_panel.set_delivery_store_health(self._delivery_store_health_snapshot)
        status = str(result.get("status", "error") or "error")
        actions = list(result.get("actions", []) or [])
        if status == "error":
            self._set_status(
                f"投递库维护失败：{result.get('error', '')}",
                STATUS_WARNING,
            )
        elif status == "recovered":
            self._set_status("投递库已从异常状态恢复", STATUS_WARNING)
            ToastNotification.show_message("投递库已自动恢复", level="WARN")
        elif self._delivery_maintenance_force_backup and "backup" in actions:
            self._set_status("投递库在线备份已完成", STATUS_SUCCESS)
            ToastNotification.show_message("投递库在线备份已完成", level="OK")

    def _on_delivery_store_maintenance_finished(self) -> None:
        thread = self._delivery_maintenance_thread
        if thread is not None:
            thread.deleteLater()
        self._delivery_maintenance_thread = None
        self._delivery_maintenance_force_backup = False

    def _open_delivery_recovery_center(self) -> None:
        dialog = self._delivery_recovery_dialog
        if dialog is not None and dialog.isVisible():
            dialog.raise_()
            dialog.activateWindow()
            return
        dialog = RuntimeGuardDeliveryRecoveryDialog(
            self,
            project_root=self._project_root,
            config=self._config,
        )
        self._delivery_recovery_dialog = dialog
        dialog.restore_completed.connect(self._on_delivery_restore_completed)
        dialog.finished.connect(self._on_delivery_recovery_dialog_finished)
        dialog.show()

    def _on_delivery_restore_completed(self, result: dict) -> None:
        self._delivery_store_health_snapshot = dict(result or {})
        self._alert_panel.set_delivery_store_health(self._delivery_store_health_snapshot)
        self._refresh()
        self._set_status("投递库恢复完成，恢复前安全备份已保留", STATUS_SUCCESS)
        ToastNotification.show_message("投递库恢复完成", level="OK")

    def _on_delivery_recovery_dialog_finished(self) -> None:
        dialog = self._delivery_recovery_dialog
        if dialog is not None:
            dialog.deleteLater()
        self._delivery_recovery_dialog = None

    def _probe_notification_channels(self) -> None:
        thread = self._notification_probe_thread
        if thread is not None and thread.isRunning():
            self._show_status_warning("通知通道正在检测，请等待当前检测完成")
            return
        self._alert_panel.set_notification_health(running=True)
        thread = RuntimeGuardNotificationProbeThread(self._config, self)
        self._notification_probe_thread = thread
        thread.result_ready.connect(self._on_notification_probe_done)
        thread.finished.connect(self._on_notification_probe_finished)
        thread.start()

    def _on_notification_probe_done(self, result: dict) -> None:
        self._notification_health_snapshot = dict(result or {})
        self._alert_panel.set_notification_health(self._notification_health_snapshot)
        status = str(result.get("status", "error") or "error")
        messages = {
            "healthy": "通知通道检测完成，所有已启用通道均正常",
            "degraded": "通知通道检测完成，部分通道发送失败",
            "disabled": "通知通道检测完成，当前没有启用通道",
            "error": f"通知通道检测失败：{result.get('error', '')}",
        }
        message = messages.get(status, messages["error"])
        if status == "healthy":
            self._set_status(message, STATUS_SUCCESS)
            ToastNotification.show_message(message, level="OK")
        else:
            self._show_status_warning(message)

    def _on_notification_probe_finished(self) -> None:
        thread = self._notification_probe_thread
        if thread is not None:
            thread.deleteLater()
        self._notification_probe_thread = None

    def _export_alert_audit(self, status: str = "") -> None:
        try:
            result = export_runtime_guard_alert_audit(
                project_root=self._project_root,
                status=status,
                limit=self._alert_audit_export_limit,
                config=self._config,
            )
        except Exception as exc:
            self._show_status_error(f"运行守护处置审计导出失败：{exc}")
            return
        self._last_export_path = str(result.get("csv_path", "") or "")
        count = int(result.get("event_count", 0) or 0)
        delivery_count = int(result.get("delivery_count", 0) or 0)
        summary = dict(result.get("summary", {}) or {})
        submission_rate = float(
            summary.get(
                "notification_submission_rate_pct",
                summary.get("notification_delivery_rate_pct", 0.0),
            )
            or 0.0
        )
        delivery_rate = float(summary.get("notification_delivery_rate_pct", 0.0) or 0.0)
        dead_letters = int(summary.get("notification_dead_letter_count", 0) or 0)
        p95_latency = float(summary.get("delivery_p95_latency_ms", 0.0) or 0.0)
        recovery_rate = float(summary.get("recovery_rate_pct", 0.0) or 0.0)
        message = (
            f"已导出 {count} 条告警和 {delivery_count} 条投递历史，"
            f"通知提交率 {submission_rate:.1f}%、"
            f"送达率 {delivery_rate:.1f}%、"
            f"死信 {dead_letters}、P95 {p95_latency:.1f} ms、"
            f"恢复率 {recovery_rate:.1f}%：{self._last_export_path}"
        )
        self._set_status(message, STATUS_SUCCESS)
        ToastNotification.show_message(message, level="OK")

    def _populate_sample_table(self, samples) -> None:
        self._sample_table.setRowCount(len(samples))
        for row, sample in enumerate(samples):
            gpu_memory = coerce_optional_metric(getattr(sample, "gpu_memory_pct", None))
            gpu_temperature = coerce_optional_metric(getattr(sample, "gpu_temperature_c", None))
            gpu_text = (
                f"{'-' if gpu_memory is None else f'{float(gpu_memory):.1f}%'} / "
                f"{'-' if gpu_temperature is None else f'{float(gpu_temperature):.1f}°C'}"
            )
            protection = (
                "降级"
                if coerce_record_flag(getattr(sample, "inference_degraded", False))
                else "压力"
                if coerce_record_flag(getattr(sample, "inference_memory_alert_active", False))
                else "正常"
            )
            values = [
                sample.sampled_at,
                f"{sample.memory_mb:.1f}",
                f"{sample.cpu_percent:.1f}%",
                gpu_text,
                f"{sample.fps:.1f}",
                str(sample.thread_count),
                protection,
                str(sample.error_count),
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if col == 6 and protection != "正常":
                    item.setForeground(QColor("#F59E0B"))
                if col == 7 and int(sample.error_count or 0) > 0:
                    item.setForeground(QColor("#F59E0B"))
                self._sample_table.setItem(row, col, item)

    def _build_detail_text(self, snapshot, inspections, reports, guard_events) -> str:
        lines = [build_runtime_guard_snapshot_text(snapshot)]
        lines.extend(["", "运行守护告警联动："])
        if guard_events:
            for item in guard_events[:5]:
                lines.append(
                    f"- {item.created_at} | {item.category} | {item.severity} | "
                    f"{getattr(item, 'status', '待确认')} | "
                    f"工单 {item.ticket_id or '-'} | {item.summary}"
                )
        else:
            lines.append("- 暂无运行守护联动工单；内存持续增长、线程过多或 FPS 过低时会自动生成。")

        lines.extend(["", "最近巡检记录："])
        if inspections:
            for item in inspections[:5]:
                lines.append(
                    f"- {item.checked_at} | 运行 {format_duration(item.uptime_s)} | "
                    f"内存 {item.memory_mb:.1f} MB | FPS {item.fps:.1f} | 风险 {item.error_count} | {item.report_path}"
                )
        else:
            lines.append("- 暂无巡检记录，建议先点击「执行稳定性巡检」。")

        lines.extend(["", "日报 / 周报："])
        if reports:
            for item in reports[:5]:
                avg_gpu_memory = float(getattr(item, "avg_gpu_memory_pct", 0.0) or 0.0)
                max_gpu_temperature = float(getattr(item, "max_gpu_temperature_c", 0.0) or 0.0)
                pressure_samples = int(getattr(item, "pressure_sample_count", 0) or 0)
                degraded_samples = int(getattr(item, "degraded_sample_count", 0) or 0)
                lines.append(
                    f"- {item.generated_at} | {item.period} | 样本 {item.sample_count} | "
                    f"平均内存 {item.avg_memory_mb:.1f} MB | 平均 FPS {item.avg_fps:.1f} | "
                    f"GPU {avg_gpu_memory:.1f}% / {max_gpu_temperature:.1f}°C | "
                    f"压力/降级 {pressure_samples}/{degraded_samples} | {item.report_path}"
                )
        else:
            lines.append("- 暂无日报或周报，建议点击「生成日报」建立基线。")
        return "\n".join(lines)

    def _record_manual_sample(self) -> None:
        sample = record_stability_sample(
            project_root=self._project_root,
            app_started_at=self._started_at,
            fps=self._latest_fps,
            config=self._config,
        )
        events = self._link_guard_alerts(silent=True, refresh=False)
        self._refresh()
        suffix = f"，已生成 {len(events)} 条联动工单" if events else ""
        ToastNotification.show_message(f"运行守护采样已记录：{sample.sampled_at}{suffix}", level="OK")

    def _record_auto_sample(self) -> None:
        record_stability_sample(
            project_root=self._project_root,
            app_started_at=self._started_at,
            fps=self._latest_fps,
            config=self._config,
        )
        self._link_guard_alerts(silent=True, refresh=False)
        generate_stability_period_report(
            project_root=self._project_root,
            period="daily",
            config=self._config,
        )
        if time.localtime().tm_wday == 0:
            generate_stability_period_report(
                project_root=self._project_root,
                period="weekly",
                config=self._config,
            )
        self._refresh()

    def _run_inspection(self) -> None:
        record = run_stability_inspection(
            project_root=self._project_root,
            app_started_at=self._started_at,
            fps=self._latest_fps,
            config=self._config,
        )
        self._last_report_path = record.report_path
        events = self._link_guard_alerts(silent=True, refresh=False)
        self._refresh()
        suffix = f"，已生成 {len(events)} 条联动工单" if events else ""
        ToastNotification.show_message(f"稳定性巡检已完成：{record.report_path}{suffix}", level="OK")

    def _link_guard_alerts(self, silent: bool = False, refresh: bool = True):
        events = link_runtime_guard_alerts(
            project_root=self._project_root,
            config=self._config,
        )
        if refresh:
            self._refresh()
        if events:
            message = f"运行守护告警联动已生成 {len(events)} 条处置工单，并推送到消息中心"
            self._set_status(message, STATUS_SUCCESS)
            if not silent:
                ToastNotification.show_message(message, level="OK")
        elif not silent:
            ToastNotification.show_message("当前运行守护采样未达到告警联动阈值", level="INFO")
        return events

    def _generate_period_report(self, period: str) -> None:
        record_stability_sample(
            project_root=self._project_root,
            app_started_at=self._started_at,
            fps=self._latest_fps,
            config=self._config,
        )
        report = generate_stability_period_report(
            project_root=self._project_root,
            period=period,
            config=self._config,
        )
        self._last_report_path = report.report_path
        self._refresh()
        label = "周报" if report.period == "weekly" else "日报"
        ToastNotification.show_message(f"稳定性{label}已生成：{report.report_path}", level="OK")

    def _open_last_report(self) -> None:
        if not self._last_report_path:
            self._show_status_warning("暂无可打开的稳定性报告，请先生成日报、周报或巡检报告")
            return
        path = Path(self._last_report_path)
        if not path.exists():
            self._show_status_error(f"报告文件不存在：{path}")
            return
        if QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            self._set_status(f"已打开最近稳定性报告：{path}", STATUS_SUCCESS)
            ToastNotification.show_message("已打开最近稳定性报告", level="OK")
        else:
            self._show_status_error("打开稳定性报告失败，请检查文件权限")

    def feed_stats(self, stats: dict, cam_id: int = 0) -> None:
        try:
            self._latest_fps = float(stats.get("fps", self._latest_fps) or self._latest_fps)
        except (TypeError, ValueError) as exc:
            logger.debug("Ignoring invalid runtime-guard FPS value: %s", exc)

    def closeEvent(self, event) -> None:
        self._refresh_timer.stop()
        self._sample_timer.stop()
        self._notification_maintenance_timer.stop()
        self._delivery_maintenance_timer.stop()
        thread = self._notification_probe_thread
        if thread is not None and thread.isRunning():
            thread.requestInterruption()
            thread.wait()
        maintenance_thread = self._delivery_maintenance_thread
        if maintenance_thread is not None and maintenance_thread.isRunning():
            maintenance_thread.requestInterruption()
            maintenance_thread.wait()
        recovery_dialog = self._delivery_recovery_dialog
        if recovery_dialog is not None:
            recovery_dialog.wait_for_workers()
            recovery_dialog.close()
        super().closeEvent(event)


__all__ = ["RuntimeGuardPage"]
