#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Miss-detection export workflow for ValidatePage."""
from __future__ import annotations

from yolov8.gui.widgets.validate_page_common import *  # noqa: F401,F403


class ValidatePageExportMixin:
    """Miss-detection export workflow for ValidatePage."""

    def _on_pick_export_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "选择漏检图片导出目录")
        if d:
            self._export_output_dir = d
            self._exp_out_lbl.setText(Path(d).name)
            self._exp_out_lbl.setToolTip(d)

    def _on_export_start(self) -> None:
        if self._export_thread and self._export_thread.isRunning():
            ToastNotification.show_message("导出任务正在运行，请稍候", level="WARN")
            return

        if not self._model_path:
            ToastNotification.show_message("请先选择模型权重", level="WARN")
            return
        if not self._data_path:
            ToastNotification.show_message("请先选择数据集 YAML", level="WARN")
            return

        # 决定输出目录
        if self._export_output_dir:
            out_dir = self._export_output_dir
        else:
            out_dir = str(Path(self._data_path).parent / "mined_hard_samples")
            self._exp_out_lbl.setText("mined_hard_samples/ (自动)")
            self._exp_out_lbl.setToolTip(out_dir)

        self._exp_progress.setRange(0, 0)   # busy indicator
        self._exp_log_lbl.setText("准备推理...")
        self._btn_export.setEnabled(False)

        self._export_thread = _page_attr("_MisDetectExportThread")(
            model_path=self._model_path,
            data_config=self._data_path,
            output_dir=out_dir,
            iou_threshold=self._iou_spin.value(),
            conf_threshold=self._conf_spin.value(),
            max_export=self._max_exp_spin.value(),
            parent=self,
        )
        self._export_thread.progress_changed.connect(self._on_export_progress)
        self._export_thread.log_line.connect(
            lambda msg: self._exp_log_lbl.setText(msg[-60:] if len(msg) > 60 else msg)
        )
        self._export_thread.finished_ok.connect(self._on_export_done)
        self._export_thread.error_occurred.connect(
            lambda e: (
                self._exp_log_lbl.setText(f"❌ {e[:60]}"),
                self._btn_export.setEnabled(True),
                self._exp_progress.setRange(0, 100),
            )
        )
        self._export_thread.finished.connect(
            lambda: self._btn_export.setEnabled(True)
        )
        self._export_thread.start()

    def _on_export_progress(self, cur: int, total: int, name: str) -> None:
        if total > 0:
            self._exp_progress.setRange(0, total)
            self._exp_progress.setValue(cur)
        self._exp_log_lbl.setText(f"[{cur}/{total}] {name[:40]}")

    def _on_export_done(self, output_dir: str, count: int) -> None:
        self._exp_progress.setRange(0, 100)
        self._exp_progress.setValue(100)
        self._exp_log_lbl.setText(f"✅ 完成！漏检导出 {count} 张 → {Path(output_dir).name}")
        queued_count = 0
        try:
            queued = _page_attr("record_active_learning_batch")(
                output_dir,
                reason="验证导出的漏检/误检样本",
                source="模型验证页",
                model_path=self._model_path,
                dataset_path=self._data_path,
            )
            queued_count = len(queued)
        except Exception as exc:
            logger.warning("登记主动学习样本失败: %s", exc)
        ToastNotification.show_message(
            f"漏检导出完成！共 {count} 张，已加入主动学习样本池 {queued_count} 张 → {Path(output_dir).name}",
            level="OK",
        )


__all__ = ["ValidatePageExportMixin"]
