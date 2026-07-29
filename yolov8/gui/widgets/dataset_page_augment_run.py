#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DatasetPage augmentation execution entry point."""

from __future__ import annotations

import sys


def _augment_tabs_facade():
    module = sys.modules.get("yolov8.gui.widgets.dataset_page_augment_tabs")
    if module is None:
        from yolov8.gui.widgets import dataset_page_augment_tabs as module
    return module


def _on_augment_run(self) -> None:
    if self._thread and self._thread.isRunning():
        _augment_tabs_facade()._show_dataset_augment_toast(
            "已有数据集任务正在运行", "WARN"
        )
        return

    img_dir = getattr(self, "_a_img_path", "")
    lbl_dir = getattr(self, "_a_lbl_path", "")
    if not img_dir or not lbl_dir:
        _augment_tabs_facade()._show_dataset_augment_toast("请先选择图像目录和标签目录。", "WARN")
        return

    ops = self._current_augmentation_preset_payload()["strategies"]
    if not any(ops.values()):
        _augment_tabs_facade()._show_dataset_augment_toast("请至少勾选一种增强策略。", "WARN")
        return

    out_dir = getattr(self, "_a_out_path", "")
    self._a_log.clear()
    self._a_prog.setValue(0)
    self._a_btn.setEnabled(False)
    self._a_btn.setText("增强中...")
    self._a_cancel_btn.setEnabled(True)
    self._thread = _augment_tabs_facade()._AugmentThread(
        img_dir,
        lbl_dir,
        out_dir,
        self._a_num.value(),
        self._a_copy_orig.isChecked(),
        ops,
        parent=self,
        task_type=str(self._a_task_type_combo.currentData() or "detect"),
        overwrite=self._a_overwrite.isChecked(),
    )
    self._thread.log_msg.connect(self._a_log.append)
    self._thread.progress.connect(self._a_prog.setValue)
    self._thread.cancelled.connect(
        lambda message: _augment_tabs_facade()._show_dataset_augment_toast(
            message, "WARN"
        )
    )
    self._thread.result_ready.connect(
        lambda result: (
            self._a_preset_status.setText(
                f"增强完成，共生成 {result.get('augmented_images', 0)} 张图像。"
            ),
            _augment_tabs_facade()._show_dataset_augment_toast(
                f"增强完成，共生成 {result.get('augmented_images', 0)} 张图像。",
                "OK",
            ),
        )
    )
    self._thread.error_occurred.connect(
        lambda message: _augment_tabs_facade()._show_dataset_augment_toast(
            "增强失败："
            + _augment_tabs_facade()._dataset_augment_preview(
                message, "toast_error_message_max_chars"
            ),
            "ERROR",
        )
    )
    self._thread.finished.connect(
        lambda: (
            self._a_btn.setEnabled(True),
            self._a_btn.setText("开始增强"),
            self._a_cancel_btn.setEnabled(False),
        )
    )
    self._thread.start()


def _on_augment_cancel(self) -> None:
    if not self._thread or not self._thread.isRunning():
        return
    self._thread.requestInterruption()
    self._a_cancel_btn.setEnabled(False)
    _augment_tabs_facade()._show_dataset_augment_toast("正在取消数据增强...", "INFO")
