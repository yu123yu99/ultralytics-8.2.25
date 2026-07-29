#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生产驾驶舱总览页。"""
from __future__ import annotations

import time
import logging

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QLabel,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.widgets.gui_defaults import get_gui_float_default, get_gui_int_default
from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.gui.widgets.responsive_layout import ResponsiveFlowLayout
from yolov8.gui.widgets.yolo_support_panel import (
    create_yolo_support_panel,
    populate_yolo_support_panel,
)
from yolov8.utils.ops_feature_hub import (
    build_camera_health_history_preview,
    build_multi_site_ops_overview,
    build_production_dashboard_snapshot,
    evaluate_camera_health_and_degrade,
    export_production_audit_report,
    generate_camera_health_period_report,
    generate_stability_period_report,
    record_stability_sample,
    run_stability_inspection,
)
from yolov8.utils.yolo_family_adapter import build_model_profile

logger = logging.getLogger(__name__)


class _DashboardCard(QFrame):
    def __init__(self, title: str, value_object_name: str, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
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
        self.detail_label.setObjectName("MutedText")
        layout.addWidget(self.detail_label)

    def set_value(self, value: str, detail: str = "") -> None:
        self.value_label.setText(value)
        self.detail_label.setText(detail)


class ProductionDashboardPage(QWidget):
    """把生产状态、模型、告警、数据和排程集中到一个首页大屏。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._config = GUIConfigManager()
        self._started_at = time.time()
        self._latest_fps = 0.0
        self._camera_stats: dict[str, dict] = {}
        self._build_ui()
        self._timer = QTimer(self)
        self._timer.setInterval(
            get_gui_int_default("production_dashboard.refresh_interval_ms")
        )
        self._timer.timeout.connect(self._refresh)
        self._timer.start()
        self._sample_timer = QTimer(self)
        self._sample_timer.setInterval(
            get_gui_int_default("production_dashboard.stability_sample_interval_ms")
        )
        self._sample_timer.timeout.connect(self._on_auto_stability_sample)
        self._sample_timer.start()
        QTimer.singleShot(
            get_gui_int_default("production_dashboard.initial_refresh_delay_ms"),
            self._refresh,
        )

    def _build_ui(self) -> None:
        self.setObjectName("ProductionDashboardPage")
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        title_box = QVBoxLayout()
        title = QLabel("生产驾驶舱总览")
        title.setObjectName("PageTitle")
        title_box.addWidget(title)
        subtitle = QLabel("集中查看摄像头、模型发布、告警工单、验证指标、数据质量、排程任务和稳定性巡检。")
        subtitle.setObjectName("MutedText")
        title_box.addWidget(subtitle)
        root.addLayout(title_box)

        actions = ResponsiveFlowLayout(horizontal_spacing=8, vertical_spacing=8)

        refresh_btn = QPushButton("刷新总览")
        refresh_btn.setObjectName("BtnPrimary")
        refresh_btn.clicked.connect(self._refresh)
        actions.addWidget(refresh_btn)

        stability_btn = QPushButton("执行稳定性巡检")
        stability_btn.setObjectName("BtnSecondary")
        stability_btn.clicked.connect(self._on_run_stability)
        actions.addWidget(stability_btn)

        camera_health_btn = QPushButton("摄像头健康降级")
        camera_health_btn.setObjectName("BtnSecondary")
        camera_health_btn.clicked.connect(self._on_camera_health_degrade)
        actions.addWidget(camera_health_btn)

        camera_history_btn = QPushButton("摄像头健康历史")
        camera_history_btn.setObjectName("BtnSecondary")
        camera_history_btn.clicked.connect(self._on_open_camera_health_history)
        actions.addWidget(camera_history_btn)

        report_btn = QPushButton("生成稳定性日报")
        report_btn.setObjectName("BtnSecondary")
        report_btn.clicked.connect(self._on_generate_stability_report)
        actions.addWidget(report_btn)

        audit_btn = QPushButton("导出生产审计")
        audit_btn.setObjectName("BtnSecondary")
        audit_btn.clicked.connect(self._on_export_audit_report)
        actions.addWidget(audit_btn)
        root.addLayout(actions)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        self._camera_card = _DashboardCard("摄像头策略", "MetricValue")
        self._model_card = _DashboardCard("生产模型", "MetricValueGreen")
        self._ticket_card = _DashboardCard("告警工单", "MetricValueWarn")
        self._validation_card = _DashboardCard("最新验证", "MetricValue")
        self._dataset_card = _DashboardCard("数据质量", "MetricValue")
        self._schedule_card = _DashboardCard("排程任务", "MetricValueWarn")
        self._stability_card = _DashboardCard("稳定性巡检", "MetricValueGreen")
        self._backup_card = _DashboardCard("站点备份", "MetricValue")
        cards = [
            self._camera_card,
            self._model_card,
            self._ticket_card,
            self._validation_card,
            self._dataset_card,
            self._schedule_card,
            self._stability_card,
            self._backup_card,
        ]
        for index, card in enumerate(cards):
            grid.addWidget(card, index // 4, index % 4)
        root.addLayout(grid)

        self._detail_text = QTextEdit()
        self._detail_text.setReadOnly(True)
        self._detail_text.setObjectName("CodeDisplay")
        root.addWidget(self._detail_text, 1)

        root.addWidget(
            create_yolo_support_panel(
                self,
                self._refresh_support_panel,
                title="YOLO 支持矩阵",
                button_text="刷新支持矩阵",
                summary_text="正在读取生产驾驶舱当前模型的家族与任务能力...",
            )
        )

        self._status_lbl = QLabel("等待刷新生产驾驶舱。")
        self._status_lbl.setObjectName("MutedText")
        root.addWidget(self._status_lbl)

    def _refresh(self) -> None:
        try:
            self._refresh_impl()
        except Exception as exc:
            logger.exception("[ProductionDashboard] refresh failed")
            message = f"生产驾驶舱刷新失败: {exc}"
            self._detail_text.setPlainText(message)
            self._set_status(message, "StatusErrorLabel")

    def _set_status(self, text: str, object_name: str = "MutedText") -> None:
        self._status_lbl.setText(text)
        self._status_lbl.setStyleSheet("")
        self._status_lbl.setObjectName(object_name)
        self._status_lbl.style().unpolish(self._status_lbl)
        self._status_lbl.style().polish(self._status_lbl)

    def _report_action_error(self, action_label: str, exc: Exception, *, notify: bool = True) -> None:
        logger.exception("[ProductionDashboard] %s failed", action_label)
        message = f"{action_label}失败: {exc}"
        self._set_status(message, "StatusErrorLabel")
        if notify:
            ToastNotification.show_message(message, level="ERROR")

    def _refresh_impl(self) -> None:
        snapshot = build_production_dashboard_snapshot()
        camera_health = evaluate_camera_health_and_degrade(
            stats_by_camera=self._camera_stats,
            apply_degrade=False,
            persist=False,
        )
        self._camera_card.set_value(
            f"{snapshot.camera_policy_enabled}/{snapshot.camera_total}",
            "已启用策略 / 已登记摄像头策略",
        )
        self._model_card.set_value(
            snapshot.latest_model.split("/")[-1] if snapshot.latest_model else "未发布",
            f"发布记录 {snapshot.model_release_count} 条",
        )
        self._ticket_card.set_value(
            f"{snapshot.alert_ticket_open}/{snapshot.alert_ticket_total}",
            "待处理 / 工单总数",
        )
        self._validation_card.set_value(
            f"{snapshot.latest_validation_map50:.4f}" if snapshot.latest_validation_model else "暂无",
            snapshot.latest_validation_model or "尚无验证记录",
        )
        self._dataset_card.set_value(
            f"{snapshot.best_dataset_score:.1f}" if snapshot.best_dataset_name else "暂无",
            snapshot.best_dataset_name or "尚无数据集质量记录",
        )
        self._schedule_card.set_value(
            str(snapshot.schedule_total),
            f"到期任务 {snapshot.due_schedule_total} 条 | 资源等待 {snapshot.resource_queue_waiting} 条",
        )
        self._stability_card.set_value(snapshot.latest_stability_status, "最近一次稳定性巡检状态")
        self._backup_card.set_value(
            "已备份" if snapshot.latest_backup_dir else "未备份",
            snapshot.latest_backup_dir or "建议先创建站点级备份",
        )
        multi_sites = build_multi_site_ops_overview(persist=False)

        self._detail_text.setPlainText(
            "\n".join(
                [
                    "生产驾驶舱摘要",
                    "",
                    f"生成时间：{snapshot.generated_at}",
                    f"摄像头策略：{snapshot.camera_policy_enabled}/{snapshot.camera_total} 已启用",
                    f"生产模型：{snapshot.latest_model or '未发布'}",
                    f"告警工单：待处理 {snapshot.alert_ticket_open} / 总数 {snapshot.alert_ticket_total}",
                    f"最新验证：{snapshot.latest_validation_model or '暂无'} | mAP50={snapshot.latest_validation_map50:.4f}",
                    f"数据质量最佳：{snapshot.best_dataset_name or '暂无'} | 评分={snapshot.best_dataset_score:.1f}",
                    f"训练/验证排程：{snapshot.schedule_total} 条 | 到期 {snapshot.due_schedule_total} 条",
                    f"资源排队：{snapshot.resource_queue_waiting} 条等待资源恢复",
                    f"稳定性巡检：{snapshot.latest_stability_status}",
                    f"最近站点备份：{snapshot.latest_backup_dir or '暂无'}",
                    "",
                    "验证指标趋势折线:",
                    self._format_trend_line(snapshot.validation_trend, "mAP50"),
                    "",
                    "稳定性趋势折线:",
                    self._format_stability_line(snapshot.stability_trend),
                    "",
                    "今日高频告警类别:",
                    self._format_named_counts(snapshot.alert_top_categories, "category"),
                    "",
                    "异常摄像头榜:",
                    self._format_camera_rank(snapshot.abnormal_cameras),
                    "",
                    "摄像头健康评分:",
                    self._format_camera_health(camera_health),
                    "",
                    "摄像头健康历史中心:",
                    build_camera_health_history_preview(snapshot_limit=4),
                    "",
                    "模型发布状态时间线:",
                    self._format_release_timeline(snapshot.release_timeline),
                    "",
                    "多站点运维总览:",
                    self._format_multi_site_overview(multi_sites),
                ]
            )
        )
        self._refresh_support_panel(snapshot.latest_model)
        self._set_status(f"生产驾驶舱已刷新：{snapshot.generated_at}")

    def _refresh_support_panel(self, model_path: str = "") -> None:
        current_model = str(model_path or "").strip() or self._config.get_model_path()
        profile = build_model_profile(current_model, config=self._config)
        populate_yolo_support_panel(
            getattr(self, "_support_table", None),
            getattr(self, "_support_summary_lbl", None),
            config=self._config,
            current_profile=profile,
            summary_prefix="当前生产驾驶舱链已纳入",
        )

    def _on_run_stability(self) -> None:
        try:
            record = run_stability_inspection(
                app_started_at=self._started_at,
                fps=self._latest_fps,
            )
        except Exception as exc:
            self._report_action_error("稳定性巡检", exc)
            return
        self._refresh()
        ToastNotification.show_message(f"稳定性巡检已完成：{record.report_path}", level="OK")

    def _on_auto_stability_sample(self) -> None:
        try:
            evaluate_camera_health_and_degrade(
                stats_by_camera=self._camera_stats,
                apply_degrade=False,
                persist=True,
            )
            record_stability_sample(
                app_started_at=self._started_at,
                fps=self._latest_fps,
            )
            generate_stability_period_report(period="daily")
            if time.localtime().tm_wday == 0:
                generate_stability_period_report(period="weekly")
        except Exception as exc:
            self._report_action_error("自动稳定性采样", exc, notify=False)

    def _on_open_camera_health_history(self) -> None:
        try:
            evaluate_camera_health_and_degrade(
                stats_by_camera=self._camera_stats,
                apply_degrade=False,
                persist=True,
            )
            daily = generate_camera_health_period_report(period="daily")
            weekly = generate_camera_health_period_report(period="weekly")
        except Exception as exc:
            self._report_action_error("摄像头健康历史刷新", exc)
            return
        self._detail_text.setPlainText(
            "\n".join(
                [
                    build_camera_health_history_preview(),
                    "",
                    f"最新日报：{daily.markdown_path}",
                    f"最新周报：{weekly.markdown_path}",
                ]
            )
        )
        try:
            from PySide6.QtWidgets import QApplication

            for widget in QApplication.topLevelWidgets():
                layout_manager = getattr(widget, "_layout_manager", None)
                if layout_manager and hasattr(layout_manager, "switch_page"):
                    context = {"multi_site_tab": "camera_health_history"}
                    if hasattr(layout_manager, "switch_page_with_context"):
                        layout_manager.switch_page_with_context("multi_site_ops_center", context)
                    else:
                        layout_manager.switch_page("multi_site_ops_center")
                    if hasattr(widget, "nav_bar"):
                        widget.nav_bar.set_page("multi_site_ops_center")
                    break
        except Exception as exc:
            logger.warning("Failed to navigate to camera health history: %s", exc)
        self._set_status("摄像头健康历史中心已刷新")
        ToastNotification.show_message("摄像头健康历史中心已打开", level="OK")

    def _on_generate_stability_report(self) -> None:
        try:
            record_stability_sample(
                app_started_at=self._started_at,
                fps=self._latest_fps,
            )
            daily = generate_stability_period_report(period="daily")
            weekly = generate_stability_period_report(period="weekly")
        except Exception as exc:
            self._report_action_error("稳定性报表生成", exc)
            return
        self._refresh()
        ToastNotification.show_message(
            f"稳定性日报/周报已生成：{daily.report_path}；{weekly.report_path}",
            level="OK",
        )

    def _on_export_audit_report(self) -> None:
        try:
            report = export_production_audit_report()
        except Exception as exc:
            self._report_action_error("生产审计报告导出", exc)
            return
        self._set_status(f"生产审计报告已导出：{report.markdown_path}")
        ToastNotification.show_message(f"生产审计报告已导出：{report.markdown_path}", level="OK")

    def feed_stats(self, stats: dict, cam_id: int = 0) -> None:
        try:
            self._latest_fps = float(stats.get("fps", self._latest_fps) or self._latest_fps)
        except (TypeError, ValueError) as exc:
            logger.debug("Ignoring invalid production FPS value: %s", exc)
        camera_id = str(cam_id)
        bucket = self._camera_stats.setdefault(camera_id, {})
        bucket.update(
            {
                "fps": self._latest_fps,
                "online": True,
                "last_seen": time.time(),
                "drop_count": stats.get("drop_count", stats.get("drops", bucket.get("drop_count", 0))),
                "error_count": stats.get("error_count", stats.get("errors", bucket.get("error_count", 0))),
            }
        )

    def _on_camera_health_degrade(self) -> None:
        try:
            records = evaluate_camera_health_and_degrade(
                stats_by_camera=self._camera_stats,
                apply_degrade=True,
                persist=True,
            )
            risk_threshold = get_gui_float_default(
                "production_dashboard.camera_health_risk_threshold"
            )
            risky = [item for item in records if item.score < risk_threshold]
        except Exception as exc:
            self._report_action_error("摄像头健康降级", exc)
            return
        self._refresh()
        if risky:
            ToastNotification.show_message(f"摄像头健康降级已完成，{len(risky)} 路需要关注", level="WARN")
        else:
            ToastNotification.show_message("摄像头健康评分正常，暂无降级动作", level="OK")

    @staticmethod
    def _format_trend_line(items: list[dict], value_key: str) -> str:
        if not items:
            return "- 暂无趋势数据"
        values = [float(item.get(value_key, 0.0) or 0.0) for item in items[-12:]]
        points = " -> ".join(f"{value:.4f}" for value in values)
        latest = items[-1]
        return f"- {points}\n- 最新：{latest.get('model', '-')} | {latest.get(value_key, 0):.4f}"

    @staticmethod
    def _format_stability_line(items: list[dict]) -> str:
        if not items:
            return "- 暂无稳定性采样"
        values = [float(item.get("fps", 0.0) or 0.0) for item in items[-12:]]
        fps_line = " -> ".join(f"{value:.1f}" for value in values)
        latest = items[-1]
        return (
            f"- FPS: {fps_line}\n"
            f"- 最新内存：{float(latest.get('memory_mb', 0.0) or 0.0):.1f} MB | "
            f"风险 {int(latest.get('error_count', 0) or 0)}"
        )

    @staticmethod
    def _format_named_counts(items: list[dict], name_key: str) -> str:
        if not items:
            return "- 今日暂无告警记录"
        return "\n".join(f"- {item.get(name_key, '-')}：{item.get('count', 0)} 次" for item in items)

    @staticmethod
    def _format_camera_rank(items: list[dict]) -> str:
        if not items:
            return "- 暂无异常摄像头"
        return "\n".join(
            f"- {item.get('camera_label') or item.get('camera_id')}：评分 {item.get('score', 0)}，"
            f"待处理 {item.get('open_count', 0)}，高风险 {item.get('high_count', 0)}"
            for item in items
        )

    @staticmethod
    def _format_camera_health(items) -> str:
        if not items:
            return "- 暂无摄像头健康评分，请先配置摄像头策略。"
        return "\n".join(
            f"- {item.camera_label}：{item.score:.1f} 分，{item.status}，{item.degrade_action}"
            for item in items[:8]
        )

    @staticmethod
    def _format_release_timeline(items: list[dict]) -> str:
        if not items:
            return "- 暂无模型发布记录"
        return "\n".join(
            f"- {item.get('time', '-')} | {item.get('stage', '-')} | {item.get('model', '-')} | "
            f"审批 {item.get('approved_by', '-')}"
            for item in items
        )

    @staticmethod
    def _format_multi_site_overview(items) -> str:
        if not items:
            return "- 暂无多站点数据"
        return "\n".join(
            f"- {item.site_name}：{item.risk_level}风险 {item.risk_score:.1f}，"
            f"摄像头 {item.camera_policy_enabled}/{item.camera_total}，未闭环工单 {item.open_ticket_total}"
            for item in items[:6]
        )


    def closeEvent(self, event) -> None:
        for name in ("_timer", "_sample_timer"):
            timer = getattr(self, name, None)
            if timer is not None:
                timer.stop()
        super().closeEvent(event)


__all__ = ["ProductionDashboardPage"]
