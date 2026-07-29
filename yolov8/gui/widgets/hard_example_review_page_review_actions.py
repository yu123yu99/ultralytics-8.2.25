#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Review list rendering, single-sample actions, and commit workflow."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QThread
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import QFileDialog, QListWidgetItem, QMessageBox

from yolov8.gui.widgets.hard_example_review_helpers import _CommitWorker
from yolov8.utils.ops_feature_hub import (
    ACTIVE_LEARNING_STATUS_ACCEPTED,
    ACTIVE_LEARNING_STATUS_PENDING,
    ACTIVE_LEARNING_STATUS_REJECTED,
    ACTIVE_LEARNING_STATUS_TRAINING,
)

_TEXT_MUTED = "#6B7280"
_SUCCESS = "#10B981"
_WARN = "#F59E0B"
_ERROR = "#EF4444"
_INDIGO = "#6366F1"


def _page_api():
    from yolov8.gui.widgets import hard_example_review_page as page_module

    return page_module

def _on_pick_scan_dir(self) -> None:
    d = QFileDialog.getExistingDirectory(self, "选择难样本目录")
    if not d:
        return
    self._clear_active_learning_context()
    self._scan_dir = d
    self._dir_lbl.setText(f"样本: {Path(d).name}")
    # 同步更新气象增强面板的默认输出路径提示
    self._weather_log_lbl.setText("就绪")
    self._weather_progress.setValue(0)
    self._status.setText("扫描中...")
    self._start_scan(d)

def _on_pick_output_dir(self) -> None:
    d = QFileDialog.getExistingDirectory(self, "选择输出数据集目录")
    if d:
        self._output_dir = d
        self._status.setText(f"输出目录: {Path(d).name}")

def _start_scan(self, scan_dir: str) -> None:
    from yolov8.core.hard_example_reviewer import HardExampleReviewer
    try:
        self._reviewer = HardExampleReviewer(scan_dir)
        self._samples = self._reviewer.get_samples()
        if self._active_pool_mode:
            self._refresh_active_learning_context()
        self._cur_idx = 0
        self._refresh_list()
        self._update_stats()
        if self._visible_indices:
            self._cur_idx = self._visible_indices[0]
            self._show_sample(self._cur_idx)
        elif self._samples:
            self._show_sample(0)
        self._status.setText(f"已加载 {len(self._samples)} 张样本，置信度最低的排在最前")
    except Exception as exc:
        self._status.setText(f"扫描失败: {exc}")

def _refresh_list(self) -> None:
    """重建缩略图列表。"""
    self._list_widget.clear()
    from yolov8.core.hard_example_reviewer import ReviewStatus

    status_icon = {
        ReviewStatus.PENDING:  "[待]",
        ReviewStatus.APPROVED: "[通]",
        ReviewStatus.REJECTED: "[拒]",
    }
    status_color = {
        ReviewStatus.PENDING:  _TEXT_MUTED,
        ReviewStatus.APPROVED: _SUCCESS,
        ReviewStatus.REJECTED: _ERROR,
    }

    self._visible_indices = []
    status_filter = self._active_pool_status_filter()
    status_to_color = {
        ACTIVE_LEARNING_STATUS_PENDING: _WARN,
        ACTIVE_LEARNING_STATUS_ACCEPTED: _SUCCESS,
        ACTIVE_LEARNING_STATUS_REJECTED: _ERROR,
        ACTIVE_LEARNING_STATUS_TRAINING: _INDIGO,
    }

    for real_idx, s in enumerate(self._samples):
        status_text = None
        if self._active_pool_mode:
            status_text = self._visible_sample_status(s)
            if status_filter not in ("all", "", None) and status_text != status_filter:
                continue
        icon  = status_icon.get(s.status, "•")
        color = status_color.get(s.status, _TEXT_MUTED)
        if status_text is not None:
            icon = {
                ACTIVE_LEARNING_STATUS_PENDING: "○",
                ACTIVE_LEARNING_STATUS_ACCEPTED: "✓",
                ACTIVE_LEARNING_STATUS_REJECTED: "×",
                ACTIVE_LEARNING_STATUS_TRAINING: "→",
            }.get(status_text, "•")
            color = status_to_color.get(status_text, _TEXT_MUTED)
        text  = f"{icon}  {s.filename}  [{s.conf_score:.2f}]"

        item = QListWidgetItem(text)
        item.setForeground(QColor(color))
        item.setData(Qt.ItemDataRole.UserRole, real_idx)
        self._list_widget.addItem(item)
        self._visible_indices.append(real_idx)
    self._refresh_selection_summary()

def _on_select_sample(self, row: int) -> None:
    if row < 0 or row >= len(self._visible_indices):
        return
    self._cur_idx = self._visible_indices[row]
    self._show_sample(self._cur_idx)

def _show_sample(self, idx: int) -> None:
    if not self._samples:
        return
    s = self._samples[idx]
    display_total = len(self._visible_indices) if self._visible_indices else len(self._samples)
    try:
        display_index = self._visible_indices.index(idx) + 1
    except ValueError:
        display_index = idx + 1
    status_text = self._visible_sample_status(s)
    self._sample_title.setText(
        f"[{display_index}/{display_total}]  {s.filename}  "
        f"— conf={s.conf_score:.3f}  "
        f"框数={len(s.boxes)}  状态={status_text}"
    )

    # 加载图像
    try:
        px = QPixmap(str(s.image_path))
    except Exception:
        px = QPixmap()

    self._img_view.set_sample(px if not px.isNull() else None, s.boxes)

    # 同步列表选中
    target_row = display_index - 1
    if self._list_widget.currentRow() != target_row:
        self._list_widget.setCurrentRow(target_row)

def _on_approve(self) -> None:
    if self._reviewer and self._cur_idx < len(self._samples):
        current_idx = self._cur_idx
        # 将微调好的框写回
        edited_boxes = self._img_view.get_boxes()
        self._reviewer.modify_boxes(current_idx, edited_boxes)
        self._samples[current_idx].boxes = edited_boxes

        self._reviewer.approve(current_idx)
        self._samples[current_idx].status = self._reviewer.get_samples()[current_idx].status
        self._sync_active_learning_sample(ACTIVE_LEARNING_STATUS_ACCEPTED, "人工复核通过")
        self._refresh_list()
        self._update_stats()
        self._select_post_action_sample(current_idx)

def _on_reject(self) -> None:
    if self._reviewer and self._cur_idx < len(self._samples):
        current_idx = self._cur_idx
        self._reviewer.reject(current_idx)
        self._samples[current_idx].status = self._reviewer.get_samples()[current_idx].status
        self._sync_active_learning_sample(ACTIVE_LEARNING_STATUS_REJECTED, "人工复核忽略")
        self._refresh_list()
        self._update_stats()
        self._select_post_action_sample(current_idx)

def _on_restore_pending(self) -> None:
    if not self._reviewer or self._cur_idx >= len(self._samples):
        return
    from yolov8.core.hard_example_reviewer import ReviewStatus

    current_idx = self._cur_idx
    self._reviewer.set_status(current_idx, ReviewStatus.PENDING)
    self._samples[current_idx].status = self._reviewer.get_samples()[current_idx].status
    self._sync_active_learning_sample(ACTIVE_LEARNING_STATUS_PENDING, "恢复为待复核")
    self._refresh_list()
    self._update_stats()
    self._select_post_action_sample(current_idx, prefer_next=False)

def _on_prev(self) -> None:
    if self._active_pool_mode:
        self._move_visible(-1)
        return
    if self._cur_idx > 0:
        self._cur_idx -= 1
        self._show_sample(self._cur_idx)

def _on_next(self) -> None:
    if self._active_pool_mode:
        self._move_visible(1)
        return
    if self._cur_idx < len(self._samples) - 1:
        self._cur_idx += 1
        self._show_sample(self._cur_idx)

def _on_commit(self) -> None:
    if not self._output_dir:
        QMessageBox.warning(self, "提示", "请先选择输出数据集目录")
        return
    if not self._reviewer:
        return

    allowed_filenames = None
    stats  = self._reviewer.stats
    approved = stats.get("approved", 0)
    if self._active_pool_mode:
        allowed_filenames = {
            sample.filename
            for sample in self._samples
            if self._visible_sample_status(sample) == ACTIVE_LEARNING_STATUS_ACCEPTED
        }
        approved = len(allowed_filenames)
    if approved == 0:
        QMessageBox.information(self, "提示", "暂无已通过样本，请先复核")
        return

    reply = QMessageBox.question(
        self, "确认提交",
        f"将 {approved} 张已通过样本送入增量训练？\n输出目录: {self._output_dir}",
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
    )
    if reply != QMessageBox.StandardButton.Yes:
        return

    self._btn_commit.setEnabled(False)
    self._status.setText("正在提交训练集...")

    worker = _CommitWorker(
        self._reviewer,
        self._output_dir,
        trigger_train=True,
        allowed_filenames=allowed_filenames,
    )
    thread = QThread(None)
    worker.moveToThread(thread)
    thread.started.connect(worker.run)
    worker.finished.connect(lambda count, ok: self._on_commit_done(count, ok))
    worker.error.connect(lambda e: self._status.setText(f"提交失败: {e}"))
    worker.finished.connect(thread.quit)
    worker.finished.connect(worker.deleteLater)
    thread.finished.connect(thread.deleteLater)
    thread.finished.connect(lambda: self._btn_commit.setEnabled(True))
    self._commit_thread = thread
    thread.start()

def _on_commit_done(self, count: int, trained: bool) -> None:
    if self._active_pool_mode and self._reviewer:
        from yolov8.core.hard_example_reviewer import ReviewStatus

        for sample in self._samples:
            if sample.status != ReviewStatus.APPROVED:
                continue
            record = self._active_record_for_sample(sample)
            if record is None:
                continue
            _page_api().update_active_learning_sample_status(
                record.sample_id,
                ACTIVE_LEARNING_STATUS_TRAINING if trained else ACTIVE_LEARNING_STATUS_ACCEPTED,
                note="已送入增量训练" if trained else "已加入训练集，等待训练任务",
            )
        self._refresh_active_learning_context()
        self._refresh_list()
        self._update_stats()
        self._select_post_action_sample(self._cur_idx, prefer_next=False)

    msg = f"已提交 {count} 张样本"
    if trained:
        msg += "，增量训练任务已启动"
    self._status.setText(msg)
    QMessageBox.information(self, "完成", msg)

def install_hard_example_review_page_review_actions(page_cls) -> None:
    page_cls._on_pick_scan_dir = _on_pick_scan_dir
    page_cls._on_pick_output_dir = _on_pick_output_dir
    page_cls._start_scan = _start_scan
    page_cls._refresh_list = _refresh_list
    page_cls._on_select_sample = _on_select_sample
    page_cls._show_sample = _show_sample
    page_cls._on_approve = _on_approve
    page_cls._on_reject = _on_reject
    page_cls._on_restore_pending = _on_restore_pending
    page_cls._on_prev = _on_prev
    page_cls._on_next = _on_next
    page_cls._on_commit = _on_commit
    page_cls._on_commit_done = _on_commit_done


__all__ = ["install_hard_example_review_page_review_actions"]
