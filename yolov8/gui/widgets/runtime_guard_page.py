#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""长期运行守护中心页面。"""
from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import QTimer, QUrl
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.widgets.runtime_guard_page_helpers import (
    RuntimeGuardSnapshot,
    build_runtime_guard_snapshot_text,
    collect_runtime_guard_snapshot,
    format_duration,
)
from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.gui.widgets.yolo_support_panel import (
    create_yolo_support_panel,
    populate_yolo_support_panel,
)
from yolov8.utils.ops_feature_hub import (
    generate_stability_period_report,
    link_runtime_guard_alerts,
    list_runtime_guard_alert_events,
    list_stability_inspections,
    list_stability_period_reports,
    list_stability_samples,
    record_stability_sample,
    run_stability_inspection,
)
from yolov8.utils.yolo_family_adapter import build_model_profile


class _GuardCard(QFrame):
    """运行守护指标卡。"""

    def __init__(self, title: str, color: str, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("GuardCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(6)

        title_label = QLabel(title)
        title_label.setObjectName("MutedText")
        layout.addWidget(title_label)

        self.value_label = QLabel("--")
        self.value_label.setStyleSheet(f"color:{color}; font-size:22px; font-weight:800;")
        layout.addWidget(self.value_label)

        self.detail_label = QLabel("")
        self.detail_label.setWordWrap(True)
        self.detail_label.setStyleSheet("color:#6B7280; font-size:10px;")
        layout.addWidget(self.detail_label)

    def set_value(self, value: str, detail: str = "") -> None:
        self.value_label.setText(value)
        self.detail_label.setText(detail)


class RuntimeGuardPage(QWidget):
    """集中查看 GUI 长时间运行稳定性、Qt 生命周期和诊断报告。"""

    def __init__(self, parent=None, project_root: Path | None = None) -> None:
        super().__init__(parent)
        self._project_root = project_root
        self._config = GUIConfigManager()
        self._started_at = time.time()
        self._latest_fps = 0.0
        self._last_report_path = ""
        self._last_snapshot: RuntimeGuardSnapshot | None = None
        self._build_ui()

        self._refresh_timer = QTimer(self)
        self._refresh_timer.setInterval(5000)
        self._refresh_timer.timeout.connect(self._refresh)
        self._refresh_timer.start()

        self._sample_timer = QTimer(self)
        self._sample_timer.setInterval(60_000)
        self._sample_timer.timeout.connect(self._record_auto_sample)
        self._sample_timer.start()

        QTimer.singleShot(100, self._refresh)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("长期运行守护中心")
        title.setObjectName("GuardTitle")
        title_box.addWidget(title)
        subtitle = QLabel("持续观察 GUI 运行时长、内存、显存、FPS、线程、定时器、托盘和异常提醒，并生成中文稳定性报告。")
        subtitle.setObjectName("MutedText")
        title_box.addWidget(subtitle)
        header.addLayout(title_box, 1)

        actions = [
            ("刷新快照", "BtnPrimary", self._refresh),
            ("记录一次采样", "BtnSecondary", self._record_manual_sample),
            ("执行稳定性巡检", "BtnSecondary", self._run_inspection),
            ("联动告警工单", "BtnSecondary", self._link_guard_alerts),
            ("生成日报", "BtnSecondary", lambda: self._generate_period_report("daily")),
            ("生成周报", "BtnSecondary", lambda: self._generate_period_report("weekly")),
            ("打开最近报告", "BtnSecondary", self._open_last_report),
        ]
        for text, object_name, callback in actions:
            btn = QPushButton(text)
            btn.setObjectName(object_name)
            btn.clicked.connect(callback)
            header.addWidget(btn)
        root.addLayout(header)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        self._uptime_card = _GuardCard("运行时长", "#38BDF8")
        self._memory_card = _GuardCard("内存 / CPU", "#10B981")
        self._gpu_card = _GuardCard("显卡状态", "#A78BFA")
        self._fps_card = _GuardCard("实时 FPS", "#F59E0B")
        self._qt_card = _GuardCard("线程 / 定时器", "#00E5FF")
        self._report_card = _GuardCard("最近报告", "#22C55E")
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
        root.addLayout(grid)

        self._sample_table = QTableWidget(0, 6)
        self._sample_table.setObjectName("DataTable")
        self._sample_table.setHorizontalHeaderLabels(["采样时间", "内存(MB)", "CPU", "FPS", "线程", "风险"])
        self._sample_table.verticalHeader().setVisible(False)
        self._sample_table.setAlternatingRowColors(True)
        self._sample_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        root.addWidget(self._sample_table, 1)

        self._detail_text = QTextEdit()
        self._detail_text.setObjectName("CodeDisplay")
        self._detail_text.setReadOnly(True)
        root.addWidget(self._detail_text, 2)
        root.addWidget(
            create_yolo_support_panel(
                self,
                self._refresh_support_panel,
                title="YOLO æ¯æç©éµ",
                button_text="å·æ°æ¯æç©éµ",
                summary_text="æ­£å¨è¯»åè¿è¡å®æ¤é¾å½åæ¨¡åçå®¶æä¸ä»»å¡è½å...",
            )
        )

        self._status_lbl = QLabel("等待运行守护快照刷新。")
        self._status_lbl.setObjectName("MutedText")
        root.addWidget(self._status_lbl)

    def _refresh(self) -> None:
        snapshot = collect_runtime_guard_snapshot(
            app_started_at=self._started_at,
            fps=self._latest_fps,
        )
        self._last_snapshot = snapshot
        samples = list_stability_samples(project_root=self._project_root, limit=50)
        inspections = list_stability_inspections(project_root=self._project_root)
        reports = list_stability_period_reports(project_root=self._project_root)
        guard_events = list_runtime_guard_alert_events(project_root=self._project_root, limit=5)
        if reports:
            self._last_report_path = reports[0].report_path

        self._uptime_card.set_value(
            format_duration(snapshot.uptime_s),
            f"顶层窗口 {snapshot.top_level_windows} 个，Qt 控件 {snapshot.qt_widget_count} 个",
        )
        self._memory_card.set_value(
            f"{snapshot.memory_mb:.1f} MB",
            f"CPU {snapshot.cpu_percent:.1f}%",
        )
        self._gpu_card.set_value(
            "CUDA" if "CUDA 可用" in snapshot.gpu_summary else "未启用",
            snapshot.gpu_summary,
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

        self._populate_sample_table(samples)
        self._detail_text.setPlainText(
            self._build_detail_text(snapshot, inspections, reports, guard_events)
        )
        self._status_lbl.setText(f"运行守护快照已刷新：{snapshot.checked_at}，状态：{snapshot.status_text}")

    def _refresh_support_panel(self) -> None:
        profile = build_model_profile(
            self._config.get_model_path("yolov8/weights/yolov8n.pt"),
            config=self._config,
        )
        populate_yolo_support_panel(
            getattr(self, "_support_table", None),
            getattr(self, "_support_summary_lbl", None),
            config=self._config,
            current_profile=profile,
            summary_prefix="å½åè¿è¡å®æ¤é¾å·²çº³å¥",
        )

    def _populate_sample_table(self, samples) -> None:
        self._refresh_support_panel()
        self._sample_table.setRowCount(len(samples))
        for row, sample in enumerate(samples):
            values = [
                sample.sampled_at,
                f"{sample.memory_mb:.1f}",
                f"{sample.cpu_percent:.1f}%",
                f"{sample.fps:.1f}",
                str(sample.thread_count),
                str(sample.error_count),
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if col == 5 and int(sample.error_count or 0) > 0:
                    item.setForeground(QColor("#F59E0B"))
                self._sample_table.setItem(row, col, item)

    def _build_detail_text(self, snapshot, inspections, reports, guard_events) -> str:
        lines = [build_runtime_guard_snapshot_text(snapshot)]
        lines.extend(["", "运行守护告警联动："])
        if guard_events:
            for item in guard_events[:5]:
                lines.append(
                    f"- {item.created_at} | {item.category} | {item.severity} | "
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
                lines.append(
                    f"- {item.generated_at} | {item.period} | 样本 {item.sample_count} | "
                    f"平均内存 {item.avg_memory_mb:.1f} MB | 平均 FPS {item.avg_fps:.1f} | {item.report_path}"
                )
        else:
            lines.append("- 暂无日报或周报，建议点击「生成日报」建立基线。")
        return "\n".join(lines)

    def _record_manual_sample(self) -> None:
        sample = record_stability_sample(
            project_root=self._project_root,
            app_started_at=self._started_at,
            fps=self._latest_fps,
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
        )
        self._link_guard_alerts(silent=True, refresh=False)
        generate_stability_period_report(project_root=self._project_root, period="daily")
        if time.localtime().tm_wday == 0:
            generate_stability_period_report(project_root=self._project_root, period="weekly")
        self._refresh()

    def _run_inspection(self) -> None:
        record = run_stability_inspection(
            project_root=self._project_root,
            app_started_at=self._started_at,
            fps=self._latest_fps,
        )
        self._last_report_path = record.report_path
        events = self._link_guard_alerts(silent=True, refresh=False)
        self._refresh()
        suffix = f"，已生成 {len(events)} 条联动工单" if events else ""
        ToastNotification.show_message(f"稳定性巡检已完成：{record.report_path}{suffix}", level="OK")

    def _link_guard_alerts(self, silent: bool = False, refresh: bool = True):
        events = link_runtime_guard_alerts(project_root=self._project_root)
        if refresh:
            self._refresh()
        if events:
            message = f"运行守护告警联动已生成 {len(events)} 条处置工单，并推送到消息中心"
            self._status_lbl.setText(message)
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
        )
        report = generate_stability_period_report(
            project_root=self._project_root,
            period=period,
        )
        self._last_report_path = report.report_path
        self._refresh()
        label = "周报" if report.period == "weekly" else "日报"
        ToastNotification.show_message(f"稳定性{label}已生成：{report.report_path}", level="OK")

    def _open_last_report(self) -> None:
        if not self._last_report_path:
            ToastNotification.show_message("暂无可打开的稳定性报告，请先生成日报、周报或巡检报告", level="WARN")
            return
        path = Path(self._last_report_path)
        if not path.exists():
            ToastNotification.show_message(f"报告文件不存在：{path}", level="WARN")
            return
        if QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            ToastNotification.show_message("已打开最近稳定性报告", level="OK")
        else:
            ToastNotification.show_message("打开稳定性报告失败，请检查文件权限", level="WARN")

    def feed_stats(self, stats: dict, cam_id: int = 0) -> None:
        try:
            self._latest_fps = float(stats.get("fps", self._latest_fps) or self._latest_fps)
        except Exception:
            pass

    def closeEvent(self, event) -> None:
        self._refresh_timer.stop()
        self._sample_timer.stop()
        super().closeEvent(event)


__all__ = ["RuntimeGuardPage"]
