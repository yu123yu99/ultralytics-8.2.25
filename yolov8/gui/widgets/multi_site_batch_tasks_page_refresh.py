#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Refresh and table population helpers for the multi-site batch tasks page."""
from __future__ import annotations

import logging

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QTableWidgetItem

from yolov8.gui.widgets.multi_site_batch_tasks_page_common import page_attr as _page_attr


logger = logging.getLogger(__name__)


def _set_status_label(label, text: str, object_name: str = "MutedText") -> None:
    label.setText(text)
    label.setStyleSheet("")
    label.setObjectName(object_name)
    label.style().unpolish(label)
    label.style().polish(label)

def _set_status(self, text: str, object_name: str = "MutedText") -> None:
    _set_status_label(self._status_lbl, text, object_name)

def _set_scheduler_status(self, text: str, object_name: str = "MutedText") -> None:
    _set_status_label(self._scheduler_status_lbl, text, object_name)

def _set_refresh_error_view(self, message: str) -> None:
    self._sites = []
    self._overview_map = {}
    self._tasks = []
    self._schedules = []
    self._queue_items = []
    self._group_combo.blockSignals(False)
    self._populate_site_table()
    self._populate_task_table()
    self._populate_schedule_table()
    self._populate_queue_table()
    self._detail_text.setPlainText(f"多站点批量任务中心刷新失败：{message}")
    self._scheduler_detail_text.setPlainText(f"排程队列刷新失败：{message}")
    self._set_status(f"批量任务中心刷新失败：{message}", "StatusErrorLabel")
    self._set_scheduler_status(f"排程中心刷新失败：{message}", "StatusErrorLabel")

def _refresh_page(self) -> None:
    try:
        self._refresh_page_impl()
    except Exception as exc:
        logger.exception("[MultiSiteBatchTasks] refresh failed")
        self._set_refresh_error_view(str(exc))

def _refresh_page_impl(self) -> None:
    current_group = self._current_group()
    self._sites = _page_attr("list_multi_site_registry_sites")(project_root=self._project_root, enabled_only=True)
    groups = _page_attr("list_multi_site_registry_groups")(project_root=self._project_root, enabled_only=True)

    self._group_combo.blockSignals(True)
    try:
        self._group_combo.clear()
        self._group_combo.addItem("全部站点", "全部站点")
        for group_name in groups:
            self._group_combo.addItem(group_name, group_name)
        index = self._group_combo.findData(current_group)
        if index >= 0:
            self._group_combo.setCurrentIndex(index)
    finally:
        self._group_combo.blockSignals(False)

    overview = _page_attr("build_multi_site_ops_overview")(project_root=self._project_root, persist=False)
    self._overview_map = {item.site_id: item for item in overview}
    self._tasks = _page_attr("list_multi_site_batch_tasks")(project_root=self._project_root, limit=30)
    self._schedules = _page_attr("list_multi_site_batch_schedules")(project_root=self._project_root)
    self._queue_items = _page_attr("list_multi_site_batch_queue_items")(project_root=self._project_root, limit=30)
    self._populate_site_table()
    self._populate_task_table()
    self._populate_schedule_table()
    self._populate_queue_table()
    self._sync_last_open_path()
    self._refresh_detail_text()
    self._refresh_scheduler_detail_text()
    self._refresh_support_panel()
    self._set_status(
        f"批量任务中心已刷新：{len(self._sites)} 个启用站点，{len(self._tasks)} 条执行记录。"
    )
    self._set_scheduler_status(
        f"排程中心：{len(self._schedules)} 条排程，{len(self._queue_items)} 条队列记录。"
    )

def _refresh_support_panel(self) -> None:
    model_path = self._config.get_model_path()
    profile = _page_attr("build_model_profile")(model_path, config=self._config)
    _page_attr("populate_yolo_support_panel")(
        getattr(self, "_support_table", None),
        getattr(self, "_support_summary_lbl", None),
        config=self._config,
        current_profile=profile,
        summary_prefix="当前批量调度链已纳入",
    )

def _populate_site_table(self) -> None:
    self._site_table.setRowCount(0)
    visible_row = 0
    for site in self._sites:
        if not self._matches_group(site):
            continue
        overview = self._overview_map.get(site.site_id)
        values = [
            site.site_name,
            str(getattr(site, "group_name", "") or "未分组"),
            "启用" if bool(getattr(site, "enabled", True)) else "停用",
            getattr(overview, "latest_stability_status", "未采样"),
            f"{float(getattr(overview, 'risk_score', 0.0)):.1f}" if overview else "--",
            str(getattr(overview, "open_ticket_total", "--")) if overview else "--",
        ]
        self._site_table.insertRow(visible_row)
        for col, value in enumerate(values):
            item = QTableWidgetItem(str(value))
            if col == 0:
                item.setData(Qt.ItemDataRole.UserRole, site.site_id)
            self._site_table.setItem(visible_row, col, item)
        visible_row += 1

def _populate_task_table(self) -> None:
    self._task_table.setRowCount(0)
    for row, task in enumerate(self._tasks):
        self._task_table.insertRow(row)
        source_text = "排程" if str(getattr(task, "source_schedule_id", "") or "").strip() else "手动"
        values = [
            task.created_at,
            task.task_type,
            task.site_group,
            str(task.total_sites),
            f"{task.success_count}/{task.failed_count}",
            f"{float(getattr(task, 'duration_seconds', 0.0)):.2f}",
            source_text,
            task.note or (task.items[0].summary if task.items else "-"),
        ]
        for col, value in enumerate(values):
            item = QTableWidgetItem(str(value))
            if col == 0:
                item.setData(Qt.ItemDataRole.UserRole, task.task_id)
            self._task_table.setItem(row, col, item)

def _populate_schedule_table(self) -> None:
    self._schedule_table.setRowCount(0)
    visible_row = 0
    for schedule in self._schedules:
        if self._current_group() not in {"全部站点", "全部分组"} and schedule.site_group != self._current_group():
            continue
        values = [
            "启用" if schedule.enabled else "停用",
            str(getattr(schedule, "priority", 5)),
            schedule.task_type,
            schedule.site_group,
            f"{int(schedule.hour):02d}:{int(schedule.minute):02d}",
            getattr(schedule, "concurrency_key", "") or schedule.task_type,
            "开启" if bool(getattr(schedule, "resource_guard_enabled", True)) else "关闭",
            f"{schedule.retry_limit} 次 / {schedule.retry_interval_minutes} 分钟",
            schedule.next_run_at or "-",
            schedule.note or "-",
        ]
        self._schedule_table.insertRow(visible_row)
        for col, value in enumerate(values):
            item = QTableWidgetItem(str(value))
            if col == 0:
                item.setData(Qt.ItemDataRole.UserRole, schedule.schedule_id)
            self._schedule_table.setItem(visible_row, col, item)
        visible_row += 1

def _populate_queue_table(self) -> None:
    self._queue_table.setRowCount(0)
    visible_row = 0
    for queue_item in self._queue_items:
        if self._current_group() not in {"全部站点", "全部分组"} and queue_item.site_group != self._current_group():
            continue
        values = [
            queue_item.status,
            str(getattr(queue_item, "priority", 5)),
            queue_item.task_type,
            queue_item.site_group,
            queue_item.scheduled_for,
            f"{queue_item.attempts}/{queue_item.max_retries}",
            getattr(queue_item, "resource_guard_status", "") or "-",
            getattr(queue_item, "failure_category", "") or "-",
            queue_item.last_error or queue_item.last_task_id or "-",
            queue_item.last_task_id or "-",
            queue_item.report_path or "-",
        ]
        self._queue_table.insertRow(visible_row)
        for col, value in enumerate(values):
            item = QTableWidgetItem(str(value))
            if col == 0:
                item.setData(Qt.ItemDataRole.UserRole, queue_item.queue_id)
            self._queue_table.setItem(visible_row, col, item)
        visible_row += 1

def _refresh_detail_text(self) -> None:
    task = self._selected_task()
    selected_sites = self._selected_site_ids()
    lines = [
        "多站点批量执行说明：",
        "- 可按分组或选中站点批量执行同步、巡检、备份、验证。",
        "- 批量验证会优先读取站点配置中的默认模型和数据集路径。",
        "- 手动执行完成后会自动沉淀任务报告，可在下方任务表和汇总页复盘。",
        "",
        "当前筛选：",
        f"- 分组：{self._current_group()}",
        f"- 选中站点数：{len(selected_sites)}",
        "",
    ]
    if task is not None:
        lines.extend(
            [
                "当前任务：",
                f"- 时间：{task.created_at}",
                f"- 类型：{task.task_type}",
                f"- 分组：{task.site_group}",
                f"- 成功/失败：{task.success_count}/{task.failed_count}",
                f"- 耗时：{float(getattr(task, 'duration_seconds', 0.0)):.2f} 秒",
                f"- 来源：{'排程' if str(getattr(task, 'source_schedule_id', '') or '').strip() else '手动'}",
                f"- 报告：{task.report_path or '无'}",
                f"- 备注：{task.note or '无'}",
                "- 单站点结果：",
            ]
        )
        lines.extend(
            [
                f"  - {item.site_name}（{item.group_name or '未分组'}）：{item.status}；{item.summary or '-'}"
                for item in task.items[:10]
            ]
        )
    else:
        lines.extend(["当前任务：", "- 暂无批量任务记录。"])
    self._detail_text.setPlainText("\n".join(lines))
    self._sync_last_open_path()

def _refresh_scheduler_detail_text(self) -> None:
    schedule = self._selected_schedule()
    queue_item = self._selected_queue_item()
    lines = [
        "排程与队列说明：",
        "- 保存排程后会按“到点入队 -> 队列执行 -> 失败自动重试”的顺序处理。",
        "- 如果任务部分站点失败，队列会优先仅重试失败站点，避免重复执行全部站点。",
        "- 当前页面打开后会每分钟自动跑一次排程周期，也可以手动立即执行。",
        "",
    ]
    if schedule is not None:
        lines.extend(
            [
                "选中排程：",
                f"- 类型：{schedule.task_type}",
                f"- 分组：{schedule.site_group}",
                f"- 时间：{int(schedule.hour):02d}:{int(schedule.minute):02d}",
                f"- 优先级：{getattr(schedule, 'priority', 5)}",
                f"- 并发分组键：{getattr(schedule, 'concurrency_key', '') or schedule.task_type}",
                f"- 执行前资源检查：{'开启' if bool(getattr(schedule, 'resource_guard_enabled', True)) else '关闭'}",
                f"- 重试策略：{schedule.retry_limit} 次 / {schedule.retry_interval_minutes} 分钟",
                f"- 下次执行：{schedule.next_run_at or '-'}",
                f"- 上次状态：{schedule.last_status or '-'}",
                f"- 备注：{schedule.note or '无'}",
                "",
            ]
        )
    if queue_item is not None:
        lines.extend(
            [
                "选中队列项：",
                f"- 状态：{queue_item.status}",
                f"- 优先级：{getattr(queue_item, 'priority', 5)}",
                f"- 类型：{queue_item.task_type}",
                f"- 分组：{queue_item.site_group}",
                f"- 计划执行：{queue_item.scheduled_for}",
                f"- 并发分组键：{getattr(queue_item, 'concurrency_key', '') or queue_item.task_type}",
                f"- 暂停原因：{getattr(queue_item, 'paused_reason', '') or '-'}",
                f"- 资源检查：{getattr(queue_item, 'resource_guard_status', '') or '-'}",
                f"- 资源问题：{'；'.join(getattr(queue_item, 'resource_guard_issues', []) or []) or '-'}",
                f"- 失败根因：{getattr(queue_item, 'failure_category', '') or '-'}",
                f"- 修复建议：{'；'.join(getattr(queue_item, 'failure_suggestions', []) or []) or '-'}",
                f"- 重试进度：{queue_item.attempts}/{queue_item.max_retries}",
                f"- 下次重试：{queue_item.next_retry_at or '-'}",
                f"- 最后结果：{queue_item.last_error or queue_item.last_task_id or '-'}",
                f"- 报告：{queue_item.report_path or '无'}",
            ]
        )
    if schedule is None and queue_item is None:
        lines.append("当前没有选中的排程或队列项。")
    self._scheduler_detail_text.setPlainText("\n".join(lines))
    self._sync_last_open_path()


def install_multi_site_batch_tasks_page_refresh(page_cls: type) -> None:
    page_cls._set_status = _set_status
    page_cls._set_scheduler_status = _set_scheduler_status
    page_cls._set_refresh_error_view = _set_refresh_error_view
    page_cls._refresh_page = _refresh_page
    page_cls._refresh_page_impl = _refresh_page_impl
    page_cls._refresh_support_panel = _refresh_support_panel
    page_cls._populate_site_table = _populate_site_table
    page_cls._populate_task_table = _populate_task_table
    page_cls._populate_schedule_table = _populate_schedule_table
    page_cls._populate_queue_table = _populate_queue_table
    page_cls._refresh_detail_text = _refresh_detail_text
    page_cls._refresh_scheduler_detail_text = _refresh_scheduler_detail_text
