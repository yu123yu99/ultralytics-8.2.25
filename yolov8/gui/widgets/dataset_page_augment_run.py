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
        return

    img_dir = getattr(self, "_a_img_path", "")
    lbl_dir = getattr(self, "_a_lbl_path", "")
    if not img_dir or not lbl_dir:
        _augment_tabs_facade().ToastNotification.show_message("请先选择图像目录和标签目录。", level="WARN")
        return

    ops = self._current_augmentation_preset_payload()["strategies"]
    if not any(ops.values()):
        _augment_tabs_facade().ToastNotification.show_message("请至少勾选一种增强策略。", level="WARN")
        return

    out_dir = getattr(self, "_a_out_path", "")
    self._a_log.clear()
    self._a_prog.setValue(0)
    self._a_btn.setEnabled(False)
    self._a_btn.setText("增强中...")
    self._thread = _augment_tabs_facade()._AugmentThread(
        img_dir,
        lbl_dir,
        out_dir,
        self._a_num.value(),
        self._a_copy_orig.isChecked(),
        ops,
        parent=self,
    )
    self._thread.log_msg.connect(self._a_log.append)
    self._thread.progress.connect(self._a_prog.setValue)
    self._thread.result_ready.connect(
        lambda result: (
            self._a_preset_status.setText(
                f"增强完成，共生成 {result.get('augmented_images', 0)} 张图像。"
            ),
            _augment_tabs_facade().ToastNotification.show_message(
                f"增强完成，共生成 {result.get('augmented_images', 0)} 张图像。",
                level="OK",
            ),
        )
    )
    self._thread.error_occurred.connect(
        lambda message: _augment_tabs_facade().ToastNotification.show_message(f"增强失败：{message[:50]}", level="ERROR")
    )
    self._thread.finished.connect(
        lambda: (
            self._a_btn.setEnabled(True),
            self._a_btn.setText("开始增强"),
        )
    )
    self._thread.start()
