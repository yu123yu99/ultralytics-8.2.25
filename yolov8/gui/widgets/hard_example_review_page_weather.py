#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Weather augmentation actions for HardExampleReviewPage."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QThread
from PySide6.QtWidgets import QFileDialog, QMessageBox

from yolov8.gui.widgets.hard_example_review_helpers import _WeatherAugWorker

def _on_pick_weather_output(self) -> None:
    d = QFileDialog.getExistingDirectory(self, "选择气象增强输出目录")
    if d:
        self._weather_output_dir = d
        self._weather_out_lbl.setText(Path(d).name)
        self._weather_out_lbl.setToolTip(d)

def _on_run_weather_aug(self) -> None:
    """启动后台气象增强线程。"""
    if not self._scan_dir:
        QMessageBox.warning(self, "提示", "请先选择并扫描样本目录")
        return
    if self._weather_thread and self._weather_thread.isRunning():
        QMessageBox.information(self, "提示", "气象增强任务正在运行中，请稍候")
        return

    # 决定输出目录
    if self._weather_output_dir:
        out_dir = self._weather_output_dir
    else:
        out_dir = str(Path(self._scan_dir).parent / "weather_aug")
        self._weather_out_lbl.setText(f"weather_aug/ (自动)")
        self._weather_out_lbl.setToolTip(out_dir)

    # 策略（取 ComboBox 第一个词）
    strategy_raw = self._weather_strategy.currentText().split()[0]
    copies = self._weather_copies.value()

    self._weather_progress.setRange(0, 0)   # 不定进度条
    self._weather_log_lbl.setText("准备中...")
    self._btn_weather_run.setEnabled(False)

    worker = _WeatherAugWorker(
        source_dir=self._scan_dir,
        output_dir=out_dir,
        strategy=strategy_raw,
        copies=copies,
    )
    thread = QThread(None)
    worker.moveToThread(thread)
    thread.started.connect(worker.run)

    worker.progress.connect(self._on_weather_progress)
    worker.log_line.connect(lambda msg: self._weather_log_lbl.setText(msg))
    worker.finished.connect(
        lambda d, n: self._on_weather_done(d, n)
    )
    worker.error.connect(
        lambda e: (
            self._weather_log_lbl.setText(f"❌ {e[:60]}"),
            self._btn_weather_run.setEnabled(True),
            self._weather_progress.setRange(0, 100),
        )
    )
    worker.finished.connect(thread.quit)
    worker.finished.connect(worker.deleteLater)
    thread.finished.connect(thread.deleteLater)
    thread.finished.connect(
        lambda: self._btn_weather_run.setEnabled(True)
    )

    self._weather_worker = worker
    self._weather_thread = thread
    thread.start()
    self._status.setText(f"气象增强运行中: 策略={strategy_raw} ×{copies} ...")

def _on_weather_progress(self, cur: int, total: int) -> None:
    if total > 0:
        self._weather_progress.setRange(0, total)
        self._weather_progress.setValue(cur)

def _on_weather_done(self, output_dir: str, count: int) -> None:
    self._weather_progress.setRange(0, 100)
    self._weather_progress.setValue(100)
    self._weather_log_lbl.setText(f"✅ 完成！共生成 {count} 张增强图片")
    self._status.setText(f"气象增强完成 → {output_dir}")

    reply = QMessageBox.question(
        self, "增强完成",
        f"气象增强图片已生成 {count} 张，保存至:\n{output_dir}\n\n"
        "是否将该目录设为难例样本目录并立即重新加载？",
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
    )
    if reply == QMessageBox.StandardButton.Yes:
        self._clear_active_learning_context()
        self._scan_dir = output_dir
        self._dir_lbl.setText(f"样本: {Path(output_dir).name}")
        self._start_scan(output_dir)

def install_hard_example_review_page_weather(page_cls) -> None:
    page_cls._on_pick_weather_output = _on_pick_weather_output
    page_cls._on_run_weather_aug = _on_run_weather_aug
    page_cls._on_weather_progress = _on_weather_progress
    page_cls._on_weather_done = _on_weather_done


__all__ = ["install_hard_example_review_page_weather"]
