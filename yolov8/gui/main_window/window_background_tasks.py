#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Background startup health and ops schedule tasks Mixin for MainWindow."""

from __future__ import annotations

import logging
from datetime import datetime

from PySide6.QtCore import QThread, QTimer, Signal

from yolov8.gui.widgets.gui_defaults import get_gui_int_default

logger = logging.getLogger(__name__)


class _StartupHealthCheckThread(QThread):
    """后台执行启动健康检查，避免窗口刚打开时卡顿。"""

    check_done = Signal(object)
    check_failed = Signal(str)

    def run(self) -> None:
        try:
            from yolov8.gui.main_window.window import collect_project_health

            self.check_done.emit(collect_project_health())
        except Exception as exc:
            logger.exception("启动健康检查失败")
            self.check_failed.emit(str(exc))


class _OpsPolicyScheduleThread(QThread):
    """Run due ops policy schedules off the UI thread."""

    schedule_done = Signal(str)
    schedule_failed = Signal(str)

    def run(self) -> None:
        try:
            from yolov8.gui.main_window.window import (
                run_due_ops_policy_schedules,
                run_due_ops_policy_digest_schedules,
            )

            schedules = run_due_ops_policy_schedules()
            digest_reports = run_due_ops_policy_digest_schedules()
            if not schedules and not digest_reports:
                return
            produced_total = sum(
                int(getattr(item, "produced_count", 0) or 0) for item in schedules
            )
            delivered_total = sum(
                int(getattr(item, "delivered_message_count", 0) or 0)
                for item in digest_reports
            )
            message = (
                f"策略编排自动运行完成：触发 {len(schedules)} 条执行排程，命中 {produced_total} 条执行；"
                f"触发 {len(digest_reports)} 条报告排程，生成 {len(digest_reports)} 份报告，投递消息中心 {delivered_total} 条。"
            )
            self.schedule_done.emit(message)
        except Exception as exc:
            logger.exception("策略编排自动排程后台执行失败")
            self.schedule_failed.emit(str(exc))


class WindowBackgroundTasksMixin:
    """MainWindow 后台启动健康检查及运维策略排程 Mixin"""

    def _setup_startup_health_check(self) -> None:
        """窗口显示后执行一次健康检查；发现提醒或异常时跳转健康中心。"""
        self._startup_health_timer = QTimer(self)
        self._startup_health_timer.setSingleShot(True)
        self._startup_health_timer.setInterval(
            get_gui_int_default("main_window.startup_health_delay_ms")
        )
        self._startup_health_timer.timeout.connect(self._run_startup_health_check)
        self._startup_health_timer.start()

    def _setup_ops_policy_schedule_runner(self) -> None:
        """启动策略编排排程轮询，让保存的自动运行计划真正落地。"""
        self._ops_policy_schedule_timer = QTimer(self)
        self._ops_policy_schedule_timer.setInterval(60_000)
        self._ops_policy_schedule_timer.timeout.connect(
            self._run_due_ops_policy_schedules_background
        )
        self._ops_policy_schedule_timer.start()

    def _run_due_ops_policy_schedules_background(self) -> None:
        if self._ops_policy_schedule_running:
            return
        self._ops_policy_schedule_running = True
        thread = _OpsPolicyScheduleThread(self)
        self._ops_policy_schedule_thread = thread
        thread.schedule_done.connect(self._on_ops_policy_schedule_done)
        thread.schedule_failed.connect(self._on_ops_policy_schedule_failed)
        thread.finished.connect(self._on_ops_policy_schedule_finished)
        thread.start()

    def _on_ops_policy_schedule_done(self, message: str) -> None:
        if not message:
            return
        from yolov8.gui.main_window.window import ToastNotification

        ToastNotification.show_message(message, level="OK")
        self._append_log(message, "OK")

    def _on_ops_policy_schedule_failed(self, message: str) -> None:
        warning = f"策略编排自动排程失败：{message}"
        logger.warning(warning)
        self._append_log(warning, "WARN")

    def _on_ops_policy_schedule_finished(self) -> None:
        self._ops_policy_schedule_running = False
        self._ops_policy_schedule_thread = None

    def _append_log(self, message: str, level: str = "INFO") -> None:
        try:
            self._layout_manager.log_card.append(message, level)
        except Exception as exc:
            logger.debug("写入主界面日志失败: %s", exc)

    def _run_startup_health_check(self) -> None:
        if self._startup_health_checked:
            return
        self._startup_health_checked = True
        self._startup_health_thread = _StartupHealthCheckThread(self)
        self._startup_health_thread.check_done.connect(self._on_startup_health_checked)
        self._startup_health_thread.check_failed.connect(
            self._on_startup_health_check_failed
        )
        self._startup_health_thread.finished.connect(
            self._on_startup_health_check_finished
        )
        self._startup_health_thread.start()

    def _on_startup_health_checked(self, results) -> None:
        from yolov8.gui.main_window.window import (
            summarize_results,
            STATUS_WARN,
            STATUS_FAIL,
            ToastNotification,
        )

        results = list(results)
        self._store_startup_health_results(results)
        summary = summarize_results(results)
        warn_count = summary.get(STATUS_WARN, 0)
        fail_count = summary.get(STATUS_FAIL, 0)
        if fail_count <= 0 and warn_count <= 0:
            return

        self._open_project_health_from_startup()
        if fail_count:
            ToastNotification.show_message(
                f"启动自检发现 {fail_count} 项异常、{warn_count} 项提醒，已打开项目健康中心。",
                level="ERROR",
            )
        else:
            ToastNotification.show_message(
                f"启动自检发现 {warn_count} 项提醒，已打开项目健康中心。",
                level="WARN",
            )

    def _on_startup_health_check_failed(self, message: str) -> None:
        self._open_project_health_from_startup()
        from yolov8.gui.main_window.window import ToastNotification

        ToastNotification.show_message(
            f"启动健康检查失败，已打开项目健康中心：{message}",
            level="ERROR",
        )

    def _on_startup_health_check_finished(self) -> None:
        self._startup_health_thread = None

    def _store_startup_health_results(self, results) -> None:
        layout_manager = getattr(self, "_layout_manager", None)
        if layout_manager is None:
            return
        checked_at = datetime.now()
        prime_lazy_page = getattr(layout_manager, "prime_lazy_page", None)
        if callable(prime_lazy_page) and prime_lazy_page(
            "project_health",
            initial_results=list(results),
            initial_checked_at=checked_at,
            defer_initial_health=False,
        ):
            return

        get_loaded_page = getattr(layout_manager, "get_loaded_page", None)
        page = (
            get_loaded_page("project_health")
            if callable(get_loaded_page)
            else None
        )
        apply_results = getattr(page, "_apply_health_results", None)
        if callable(apply_results):
            try:
                apply_results(results, checked_at=checked_at)
                page._skip_next_activation_refresh = True
            except Exception:
                logger.exception("复用启动健康检查结果失败")

    def _open_project_health_from_startup(self) -> None:
        try:
            self.nav_bar.set_page("project_health")
        except Exception as exc:
            logger.warning("启动自检跳转项目健康中心失败: %s", exc)
