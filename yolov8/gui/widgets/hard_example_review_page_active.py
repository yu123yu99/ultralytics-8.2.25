#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Active-learning state, filters, batch actions, and stats."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QMessageBox

from yolov8.utils.ops_feature_hub import (
    ACTIVE_LEARNING_STATUS_ACCEPTED,
    ACTIVE_LEARNING_STATUS_PENDING,
    ACTIVE_LEARNING_STATUS_REJECTED,
    ACTIVE_LEARNING_STATUS_TRAINING,
)


def _page_api():
    from yolov8.gui.widgets import hard_example_review_page as page_module

    return page_module

def _sample_path_key(self, path: str | Path) -> str:
    return str(Path(path).resolve())

def _clear_active_learning_context(self) -> None:
    self._active_pool_mode = False
    self._active_pool_records = []
    self._active_pool_by_image = {}
    if hasattr(self, "_pool_summary_lbl"):
        self._pool_summary_lbl.setText("普通样本目录")

def _refresh_active_learning_context(self) -> None:
    self._active_pool_records = _page_api().list_active_learning_samples()
    self._active_pool_by_image = {
        self._sample_path_key(record.stored_image): record
        for record in self._active_pool_records
        if getattr(record, "stored_image", "")
    }
    summary = _page_api().summarize_active_learning_status(self._active_pool_records)
    if hasattr(self, "_pool_summary_lbl"):
        self._pool_summary_lbl.setText(
            "样本池：待复核 {0} | 已采纳 {1} | 已忽略 {2} | 已送训练 {3}".format(
                summary.get(ACTIVE_LEARNING_STATUS_PENDING, 0),
                summary.get(ACTIVE_LEARNING_STATUS_ACCEPTED, 0),
                summary.get(ACTIVE_LEARNING_STATUS_REJECTED, 0),
                summary.get(ACTIVE_LEARNING_STATUS_TRAINING, 0),
            )
        )

def _active_pool_status_filter(self) -> str:
    if not hasattr(self, "_pool_filter_combo"):
        return "all"
    return self._pool_filter_combo.currentData() or "all"

def _active_record_for_sample(self, sample):
    return self._active_pool_by_image.get(self._sample_path_key(sample.image_path))

def _visible_sample_status(self, sample) -> str:
    if self._active_pool_mode:
        record = self._active_record_for_sample(sample)
        if record is not None:
            return record.status
    return getattr(getattr(sample, "status", ""), "value", getattr(sample, "status", ""))

def _move_visible(self, offset: int) -> None:
    if not self._visible_indices:
        return
    try:
        current_pos = self._visible_indices.index(self._cur_idx)
    except ValueError:
        current_pos = 0
    target_pos = max(0, min(len(self._visible_indices) - 1, current_pos + offset))
    self._cur_idx = self._visible_indices[target_pos]
    self._show_sample(self._cur_idx)

def _select_post_action_sample(self, previous_idx: int, *, prefer_next: bool = True) -> None:
    if not self._samples:
        self._sample_title.setText("当前没有可复核样本")
        self._img_view.set_sample(None, [])
        return

    if self._visible_indices:
        target_idx = None
        if prefer_next:
            for visible_idx in self._visible_indices:
                if visible_idx > previous_idx:
                    target_idx = visible_idx
                    break
        if target_idx is None:
            for visible_idx in self._visible_indices:
                if visible_idx >= previous_idx:
                    target_idx = visible_idx
                    break
        if target_idx is None:
            target_idx = self._visible_indices[-1]
        self._cur_idx = target_idx
        self._show_sample(target_idx)
        return

    self._cur_idx = min(max(previous_idx, 0), len(self._samples) - 1)
    self._show_sample(self._cur_idx)

def _selected_sample_indices(self) -> list[int]:
    list_widget = getattr(self, "_list_widget", None)
    if list_widget is None:
        return []
    indices: list[int] = []
    for item in list_widget.selectedItems():
        sample_idx = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(sample_idx, int) and 0 <= sample_idx < len(self._samples):
            indices.append(sample_idx)
    return sorted(set(indices))

def _refresh_selection_summary(self) -> None:
    selected_count = len(self._selected_sample_indices())
    visible_count = len(self._visible_indices) if self._visible_indices else 0
    if hasattr(self, "_selection_summary_lbl"):
        self._selection_summary_lbl.setText(f"已选 {selected_count} / {visible_count}")
    if hasattr(self, "_btn_select_all_visible"):
        self._btn_select_all_visible.setEnabled(visible_count > 0)
    if hasattr(self, "_btn_clear_selection"):
        self._btn_clear_selection.setEnabled(selected_count > 0)
    for attr_name in ("_btn_batch_approve", "_btn_batch_reject", "_btn_batch_restore"):
        button = getattr(self, attr_name, None)
        if button is not None:
            button.setEnabled(selected_count > 0)

def _on_sample_selection_changed(self) -> None:
    self._refresh_selection_summary()

def _sync_active_learning_sample_for_index(self, sample_idx: int, status: str, note: str) -> None:
    if not self._active_pool_mode or not (0 <= sample_idx < len(self._samples)):
        return
    record = self._active_record_for_sample(self._samples[sample_idx])
    if record is None:
        return
    _page_api().update_active_learning_sample_status(record.sample_id, status, note=note)

def _sync_active_learning_sample(self, status: str, note: str) -> None:
    self._sync_active_learning_sample_for_index(self._cur_idx, status, note)
    self._refresh_active_learning_context()

def _on_open_active_learning_pool(self) -> None:
    try:
        from yolov8.utils.common.path import get_path_helper

        pool_dir = get_path_helper().project_root / "runs" / "active_learning" / "images"
    except Exception:
        pool_dir = Path("runs/active_learning/images")
    if not pool_dir.is_dir():
        QMessageBox.information(
            self,
            "待复核样本池",
            "当前还没有主动学习待复核样本。验证页导出漏检/误检或数据集浏览器标记难例后会自动进入这里。",
        )
        return
    self._active_pool_mode = True
    self._refresh_active_learning_context()
    self._scan_dir = str(pool_dir)
    self._dir_lbl.setText(f"样本池: {pool_dir.name}")
    self._status.setText("正在加载主动学习待复核样本池...")
    self._start_scan(str(pool_dir))

def _on_refresh_active_learning_pool(self) -> None:
    if not self._active_pool_mode:
        self._status.setText("当前不是主动学习样本池模式")
        return
    self._refresh_active_learning_context()
    if self._scan_dir:
        self._start_scan(str(self._scan_dir))

def _on_active_pool_filter_changed(self) -> None:
    if not self._active_pool_mode:
        return
    self._refresh_list()
    self._update_stats()
    if self._visible_indices:
        self._cur_idx = self._visible_indices[0]
        self._show_sample(self._cur_idx)
    else:
        self._sample_title.setText("当前筛选条件下没有样本")
        self._img_view.set_sample(None, [])

def _on_select_all_visible(self) -> None:
    if getattr(self, "_list_widget", None) is None or self._list_widget.count() == 0:
        self._refresh_selection_summary()
        return
    self._list_widget.selectAll()
    self._refresh_selection_summary()

def _on_clear_sample_selection(self) -> None:
    if getattr(self, "_list_widget", None) is None:
        self._refresh_selection_summary()
        return
    self._list_widget.clearSelection()
    self._refresh_selection_summary()

def _apply_batch_status(self, review_status, active_status: str, note: str) -> None:
    if not self._reviewer:
        return

    selected_indices = self._selected_sample_indices()
    if not selected_indices:
        QMessageBox.information(self, "提示", "请先在左侧列表中选择至少一个样本")
        return

    from yolov8.core.hard_example_reviewer import ReviewStatus

    for sample_idx in selected_indices:
        if review_status == ReviewStatus.APPROVED:
            self._reviewer.approve(sample_idx)
        elif review_status == ReviewStatus.REJECTED:
            self._reviewer.reject(sample_idx)
        else:
            self._reviewer.set_status(sample_idx, review_status)
        self._samples[sample_idx].status = self._reviewer.get_samples()[sample_idx].status
        if self._active_pool_mode:
            self._sync_active_learning_sample_for_index(sample_idx, active_status, note)

    if self._active_pool_mode:
        self._refresh_active_learning_context()

    previous_idx = self._cur_idx
    self._refresh_list()
    self._update_stats()
    if self._visible_indices:
        self._select_post_action_sample(previous_idx, prefer_next=False)
    else:
        self._sample_title.setText("当前筛选条件下没有样本")
        self._img_view.set_sample(None, [])
    self._status.setText(f"已批量处理 {len(selected_indices)} 个样本")

def _on_batch_approve(self) -> None:
    from yolov8.core.hard_example_reviewer import ReviewStatus

    self._apply_batch_status(
        ReviewStatus.APPROVED,
        ACTIVE_LEARNING_STATUS_ACCEPTED,
        "批量采纳",
    )

def _on_batch_reject(self) -> None:
    from yolov8.core.hard_example_reviewer import ReviewStatus

    self._apply_batch_status(
        ReviewStatus.REJECTED,
        ACTIVE_LEARNING_STATUS_REJECTED,
        "批量忽略",
    )

def _on_batch_restore_pending(self) -> None:
    from yolov8.core.hard_example_reviewer import ReviewStatus

    self._apply_batch_status(
        ReviewStatus.PENDING,
        ACTIVE_LEARNING_STATUS_PENDING,
        "批量恢复待复核",
    )

def _on_export_active_learning_manifest(self) -> None:
    try:
        status = self._active_pool_status_filter() if self._active_pool_mode else None
        path = _page_api().export_active_learning_manifest(status=None if status == "all" else status)
    except Exception as exc:
        QMessageBox.critical(self, "导出失败", str(exc))
        return
    QMessageBox.information(self, "样本清单已导出", f"主动学习待复核样本清单已导出：\n{path}")

def _update_stats(self) -> None:
    if not self._reviewer:
        return
    if self._active_pool_mode:
        status_counts = {
            ACTIVE_LEARNING_STATUS_PENDING: 0,
            ACTIVE_LEARNING_STATUS_ACCEPTED: 0,
            ACTIVE_LEARNING_STATUS_REJECTED: 0,
            ACTIVE_LEARNING_STATUS_TRAINING: 0,
        }
        indices = self._visible_indices or list(range(len(self._samples)))
        for sample_idx in indices:
            sample = self._samples[sample_idx]
            status = self._visible_sample_status(sample)
            if status in status_counts:
                status_counts[status] += 1

        total = sum(status_counts.values())
        self._stat_total.setText(str(total))
        self._stat_pending.setText(str(status_counts[ACTIVE_LEARNING_STATUS_PENDING]))
        self._stat_approved.setText(str(status_counts[ACTIVE_LEARNING_STATUS_ACCEPTED]))
        self._stat_rejected.setText(str(status_counts[ACTIVE_LEARNING_STATUS_REJECTED]))

        reviewed = (
            status_counts[ACTIVE_LEARNING_STATUS_ACCEPTED]
            + status_counts[ACTIVE_LEARNING_STATUS_REJECTED]
            + status_counts[ACTIVE_LEARNING_STATUS_TRAINING]
        )
        pct = int(reviewed / total * 100) if total > 0 else 0
        self._progress.setValue(pct)
        self._btn_commit.setEnabled(
            status_counts[ACTIVE_LEARNING_STATUS_PENDING] == 0
            and status_counts[ACTIVE_LEARNING_STATUS_ACCEPTED] > 0
        )
        return

    stats = self._reviewer.stats

    self._stat_total.setText(str(stats["total"]))
    self._stat_pending.setText(str(stats["pending"]))
    self._stat_approved.setText(str(stats["approved"]))
    self._stat_rejected.setText(str(stats["rejected"]))

    total = stats["total"]
    reviewed = stats["approved"] + stats["rejected"]
    pct = int(reviewed / total * 100) if total > 0 else 0
    self._progress.setValue(pct)

    # 审完后解锁提交按钮
    if stats["pending"] == 0 and stats["approved"] > 0:
        self._btn_commit.setEnabled(True)
    else:
        self._btn_commit.setEnabled(False)

def install_hard_example_review_page_active(page_cls) -> None:
    page_cls._sample_path_key = _sample_path_key
    page_cls._clear_active_learning_context = _clear_active_learning_context
    page_cls._refresh_active_learning_context = _refresh_active_learning_context
    page_cls._active_pool_status_filter = _active_pool_status_filter
    page_cls._active_record_for_sample = _active_record_for_sample
    page_cls._visible_sample_status = _visible_sample_status
    page_cls._move_visible = _move_visible
    page_cls._select_post_action_sample = _select_post_action_sample
    page_cls._selected_sample_indices = _selected_sample_indices
    page_cls._refresh_selection_summary = _refresh_selection_summary
    page_cls._on_sample_selection_changed = _on_sample_selection_changed
    page_cls._sync_active_learning_sample_for_index = _sync_active_learning_sample_for_index
    page_cls._sync_active_learning_sample = _sync_active_learning_sample
    page_cls._on_open_active_learning_pool = _on_open_active_learning_pool
    page_cls._on_refresh_active_learning_pool = _on_refresh_active_learning_pool
    page_cls._on_active_pool_filter_changed = _on_active_pool_filter_changed
    page_cls._on_select_all_visible = _on_select_all_visible
    page_cls._on_clear_sample_selection = _on_clear_sample_selection
    page_cls._apply_batch_status = _apply_batch_status
    page_cls._on_batch_approve = _on_batch_approve
    page_cls._on_batch_reject = _on_batch_reject
    page_cls._on_batch_restore_pending = _on_batch_restore_pending
    page_cls._on_export_active_learning_manifest = _on_export_active_learning_manifest
    page_cls._update_stats = _update_stats


__all__ = ["install_hard_example_review_page_active"]
