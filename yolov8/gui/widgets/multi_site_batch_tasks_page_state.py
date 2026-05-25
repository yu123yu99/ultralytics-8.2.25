#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Selection and filter state helpers for the multi-site batch tasks page."""
from __future__ import annotations

from PySide6.QtCore import Qt


def _current_group(self) -> str:
    return str(self._group_combo.currentData() or "全部站点")

def _selected_site_ids(self) -> list[str]:
    rows = sorted({item.row() for item in self._site_table.selectedItems()})
    result = []
    for row in rows:
        item = self._site_table.item(row, 0)
        if item is None:
            continue
        site_id = str(item.data(Qt.ItemDataRole.UserRole) or "").strip()
        if site_id:
            result.append(site_id)
    return result

def _selected_task(self):
    rows = sorted({item.row() for item in self._task_table.selectedItems()})
    if not rows:
        return self._tasks[0] if self._tasks else None
    task_id = str(self._task_table.item(rows[0], 0).data(Qt.ItemDataRole.UserRole) or "")
    for item in self._tasks:
        if item.task_id == task_id:
            return item
    return None

def _selected_schedule(self):
    rows = sorted({item.row() for item in self._schedule_table.selectedItems()})
    if not rows:
        return self._schedules[0] if self._schedules else None
    schedule_id = str(self._schedule_table.item(rows[0], 0).data(Qt.ItemDataRole.UserRole) or "")
    for item in self._schedules:
        if item.schedule_id == schedule_id:
            return item
    return None

def _selected_queue_item(self):
    rows = sorted({item.row() for item in self._queue_table.selectedItems()})
    if not rows:
        return self._queue_items[0] if self._queue_items else None
    queue_id = str(self._queue_table.item(rows[0], 0).data(Qt.ItemDataRole.UserRole) or "")
    for item in self._queue_items:
        if item.queue_id == queue_id:
            return item
    return None

def _sync_last_open_path(self) -> None:
    queue_item = self._selected_queue_item()
    if queue_item is not None and str(getattr(queue_item, "report_path", "") or "").strip():
        self._last_open_path = str(queue_item.report_path)
        return
    task = self._selected_task()
    if task is not None and str(getattr(task, "report_path", "") or "").strip():
        self._last_open_path = str(task.report_path)
        return
    self._last_open_path = ""

def _matches_group(self, site) -> bool:
    group_name = str(getattr(site, "group_name", "") or "").strip() or "未分组"
    current = self._current_group()
    return current in {"全部站点", "全部分组"} or current == group_name

def _update_option_state(self) -> None:
    task_type = str(self._task_type_combo.currentData() or "sync")
    self._inspection_combo.setEnabled(task_type == "inspection")
    self._imgsz_spin.setEnabled(task_type == "validate")
    self._include_weights_cb.setEnabled(task_type == "backup")

def _apply_group_filter(self, *_args) -> None:
    self._populate_site_table()
    self._populate_schedule_table()
    self._populate_queue_table()
    self._refresh_detail_text()
    self._refresh_scheduler_detail_text()
    self._refresh_support_panel()


def install_multi_site_batch_tasks_page_state(page_cls: type) -> None:
    page_cls._current_group = _current_group
    page_cls._selected_site_ids = _selected_site_ids
    page_cls._selected_task = _selected_task
    page_cls._selected_schedule = _selected_schedule
    page_cls._selected_queue_item = _selected_queue_item
    page_cls._sync_last_open_path = _sync_last_open_path
    page_cls._matches_group = _matches_group
    page_cls._update_option_state = _update_option_state
    page_cls._apply_group_filter = _apply_group_filter
