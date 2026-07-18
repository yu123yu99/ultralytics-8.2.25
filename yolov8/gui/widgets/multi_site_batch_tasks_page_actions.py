#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Action handlers for the multi-site batch tasks page."""
from __future__ import annotations

from pathlib import Path

from yolov8.gui.widgets.multi_site_batch_tasks_page_common import page_attr as _page_attr


def _collect_schedule_kwargs(self) -> dict:
    return {
        "task_type": str(self._task_type_combo.currentData() or "sync"),
        "project_root": self._project_root,
        "site_group": self._current_group(),
        "target_site_ids": self._selected_site_ids() or None,
        "hour": self._hour_spin.value(),
        "minute": self._minute_spin.value(),
        "retry_limit": self._retry_limit_spin.value(),
        "retry_interval_minutes": self._retry_interval_spin.value(),
        "inspection_template": str(self._inspection_combo.currentData() or "delivery"),
        "include_weights": self._include_weights_cb.isChecked(),
        "validation_imgsz": self._imgsz_spin.value(),
        "priority": self._priority_spin.value(),
        "concurrency_key": self._concurrency_key_edit.text().strip(),
        "resource_guard_enabled": self._resource_guard_cb.isChecked(),
        "note": self._note_edit.text().strip(),
    }

def _execute_task(self) -> None:
    try:
        record = _page_attr("execute_multi_site_batch_task")(
            str(self._task_type_combo.currentData() or "sync"),
            project_root=self._project_root,
            site_group=self._current_group(),
            target_site_ids=self._selected_site_ids() or None,
            note=self._note_edit.text().strip(),
            inspection_template=str(self._inspection_combo.currentData() or "delivery"),
            include_weights=self._include_weights_cb.isChecked(),
            validation_imgsz=self._imgsz_spin.value(),
        )
    except Exception as exc:
        _page_attr("ToastNotification").show_message(f"批量任务执行失败：{exc}", level="WARN")
        return
    self._last_open_path = record.report_path
    self._refresh_page()
    _page_attr("ToastNotification").show_message(
        f"批量任务已完成：成功 {record.success_count}，失败 {record.failed_count}",
        level="OK" if record.failed_count == 0 else "WARN",
    )

def _save_schedule(self) -> None:
    try:
        schedule = _page_attr("save_multi_site_batch_schedule")(**self._collect_schedule_kwargs())
    except Exception as exc:
        _page_attr("ToastNotification").show_message(f"保存排程失败：{exc}", level="WARN")
        return
    self._refresh_page()
    _page_attr("ToastNotification").show_message(
        f"排程已保存：{schedule.task_type} / {schedule.site_group} / {schedule.next_run_at or '已停用'}",
        level="OK",
    )

def _delete_schedule(self) -> None:
    schedule = self._selected_schedule()
    if schedule is None:
        _page_attr("ToastNotification").show_message("请先选择要删除的排程。", level="INFO")
        return
    try:
        deleted = _page_attr("delete_multi_site_batch_schedule")(schedule.schedule_id, project_root=self._project_root)
    except Exception as exc:
        self._set_scheduler_status(f"删除排程失败：{exc}", "StatusErrorLabel")
        _page_attr("ToastNotification").show_message(f"删除排程失败：{exc}", level="ERROR")
        return
    if not deleted:
        _page_attr("ToastNotification").show_message("未找到要删除的排程记录。", level="WARN")
        return
    self._refresh_page()
    _page_attr("ToastNotification").show_message("已删除选中的排程。", level="OK")

def _pause_queue_item(self) -> None:
    queue_item = self._selected_queue_item()
    if queue_item is None:
        _page_attr("ToastNotification").show_message("请先选择要暂停的队列项。", level="INFO")
        return
    try:
        _page_attr("pause_multi_site_batch_queue_item")(queue_item.queue_id, project_root=self._project_root, reason="GUI 手动暂停")
    except Exception as exc:
        _page_attr("ToastNotification").show_message(f"暂停队列失败：{exc}", level="WARN")
        return
    self._refresh_page()
    _page_attr("ToastNotification").show_message("已暂停选中的队列项。", level="OK")

def _resume_queue_item(self) -> None:
    queue_item = self._selected_queue_item()
    if queue_item is None:
        _page_attr("ToastNotification").show_message("请先选择要恢复的队列项。", level="INFO")
        return
    try:
        _page_attr("resume_multi_site_batch_queue_item")(queue_item.queue_id, project_root=self._project_root)
    except Exception as exc:
        _page_attr("ToastNotification").show_message(f"恢复队列失败：{exc}", level="WARN")
        return
    self._refresh_page()
    _page_attr("ToastNotification").show_message("已恢复选中的队列项。", level="OK")

def _run_scheduler_cycle(self, *, silent: bool) -> None:
    try:
        result = _page_attr("run_multi_site_batch_scheduler_cycle")(
            project_root=self._project_root,
            concurrency_limit=self._concurrency_limit_spin.value(),
        )
    except Exception as exc:
        if not silent:
            _page_attr("ToastNotification").show_message(f"执行排程周期失败：{exc}", level="WARN")
        self._scheduler_status_lbl.setText(f"排程周期执行失败：{exc}")
        return
    queued = result.get("queued", [])
    processed = result.get("processed", [])
    if processed:
        for item in processed:
            if str(getattr(item, "report_path", "") or "").strip():
                self._last_open_path = str(item.report_path)
                break
    self._refresh_page()
    self._scheduler_status_lbl.setText(
        f"排程周期已执行：入队 {len(queued)} 条，处理 {len(processed)} 条。"
    )
    if not silent or queued or processed:
        _page_attr("ToastNotification").show_message(
            f"排程周期完成：入队 {len(queued)} 条，处理 {len(processed)} 条。",
            level="OK",
        )

def _on_scheduler_timer(self) -> None:
    self._run_scheduler_cycle(silent=True)

def _open_last_report(self) -> None:
    self._sync_last_open_path()
    if not self._last_open_path:
        _page_attr("ToastNotification").show_message("暂无可打开的批量任务报告。", level="WARN")
        return
    path = Path(self._last_open_path)
    if not path.exists():
        _page_attr("ToastNotification").show_message("最近批量任务报告不存在，请重新刷新或执行任务。", level="WARN")
        return
    if _page_attr("QDesktopServices").openUrl(_page_attr("QUrl").fromLocalFile(str(path))):
        _page_attr("ToastNotification").show_message("已打开最近批量任务报告。", level="OK")
    else:
        _page_attr("ToastNotification").show_message("打开批量任务报告失败，请检查系统权限。", level="WARN")


def install_multi_site_batch_tasks_page_actions(page_cls: type) -> None:
    page_cls._collect_schedule_kwargs = _collect_schedule_kwargs
    page_cls._execute_task = _execute_task
    page_cls._save_schedule = _save_schedule
    page_cls._delete_schedule = _delete_schedule
    page_cls._pause_queue_item = _pause_queue_item
    page_cls._resume_queue_item = _resume_queue_item
    page_cls._run_scheduler_cycle = _run_scheduler_cycle
    page_cls._on_scheduler_timer = _on_scheduler_timer
    page_cls._open_last_report = _open_last_report
