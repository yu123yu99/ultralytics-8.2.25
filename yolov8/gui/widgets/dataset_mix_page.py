#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""数据集混合页面。"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QWidget

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.widgets.dataset_mix_page_helpers import _MixThread, _SourceRow
from yolov8.gui.widgets.dataset_mix_page_sections import (
    install_dataset_mix_page_sections,
)
from yolov8.gui.widgets.gui_defaults import get_gui_default, get_gui_float_default
from yolov8.gui.widgets.toast_notification import ToastNotification

logger = logging.getLogger(__name__)


class DatasetMixPage(QWidget):
    """用于按权重混合多个 YOLO 数据集的页面。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._config = GUIConfigManager()
        self._rows: List[_SourceRow] = []
        self._thread: Optional[_MixThread] = None
        self._output_dir = ""
        self._last_yaml = ""
        self._build_ui()
        for weight in get_gui_default("dataset_mix.initial_source_weights"):
            self._add_source_row(default_weight=float(weight))

    def _add_source_row(self, default_weight: float | None = None) -> None:
        row = _SourceRow(index=len(self._rows))
        if default_weight is None:
            default_weight = get_gui_float_default("dataset_mix.source_default_weight")
        row._weight_spin.setValue(default_weight)
        row.remove_requested.connect(self._remove_source_row)
        self._rows.append(row)
        insert_pos = self._source_vlay.count() - 1
        self._source_vlay.insertWidget(insert_pos, row)

    def _remove_source_row(self, row: _SourceRow) -> None:
        if len(self._rows) <= 1:
            ToastNotification.show_message(
                "至少需要保留一个数据源。",
                level="WARN",
            )
            return
        self._rows.remove(row)
        self._source_vlay.removeWidget(row)
        row.deleteLater()
        for idx, source_row in enumerate(self._rows):
            source_row.set_index(idx)

    def _on_pick_output(self) -> None:
        directory = QFileDialog.getExistingDirectory(
            self,
            "选择混合数据集输出目录",
        )
        if directory:
            self._output_dir = directory
            self._out_lbl.setText(Path(directory).name)
            self._out_lbl.setToolTip(directory)
            self._out_lbl.setStyleSheet("")
            self._out_lbl.setObjectName("StatusSuccessLabel")
            self._out_lbl.style().unpolish(self._out_lbl)
            self._out_lbl.style().polish(self._out_lbl)

    def _collect_valid_sources(self) -> list[tuple[str, float]]:
        return [(row.yaml_path, row.weight) for row in self._rows if row.yaml_path]

    def _on_start_mix(self) -> None:
        if self._thread and self._thread.isRunning():
            ToastNotification.show_message(
                "已有混合任务正在运行。",
                level="WARN",
            )
            return

        valid_sources = self._collect_valid_sources()
        if not valid_sources:
            ToastNotification.show_message(
                "请至少选择一个 data.yaml 数据源。",
                level="WARN",
            )
            return

        if not self._output_dir:
            ToastNotification.show_message(
                "请选择输出目录。",
                level="WARN",
            )
            return

        self._summary_lbl.setText("")
        self._progress.setValue(0)
        self._progress_lbl.setText("准备中...")
        self._btn_mix.setEnabled(False)
        self._btn_mix.setText("混合中...")
        self._btn_use.setEnabled(False)

        self._thread = _MixThread(
            sources_info=valid_sources,
            output_dir=self._output_dir,
            total_train=self._train_spin.value(),
            total_val=self._val_spin.value(),
            parent=self,
        )
        self._thread.progress_changed.connect(self._on_progress)
        self._thread.finished_ok.connect(self._on_done)
        self._thread.error_occurred.connect(self._on_error)
        self._thread.finished.connect(self._on_thread_finished)
        self._thread.start()
        ToastNotification.show_message("数据集混合已开始。", level="INFO")

    def _on_progress(self, cur: int, total: int, msg: str) -> None:
        if total > 0:
            self._progress.setRange(0, total)
            self._progress.setValue(cur)
        self._progress_lbl.setText(msg)

    def _on_done(self, output_yaml: str, output_dir: str, total_imgs: int) -> None:
        self._last_yaml = output_yaml
        self._progress.setRange(0, 100)
        self._progress.setValue(100)
        self._progress_lbl.setText("已完成")
        self._btn_use.setEnabled(True)

        weight_info = " + ".join(
            f"{Path(row.yaml_path).stem}x{row.weight:.2f}"
            for row in self._rows
            if row.yaml_path
        )
        self._summary_lbl.setText(
            f"混合完成，总图片数: {total_imgs}\n"
            f"数据源: {weight_info}\n"
            f"配置文件: {output_yaml}"
        )
        ToastNotification.show_message(
            f"混合完成: {total_imgs} 张图片 -> {Path(output_dir).name}",
            level="OK",
        )

    def _on_error(self, msg: str) -> None:
        self._progress_lbl.setText(f"失败: {msg[:80]}")
        ToastNotification.show_message(f"混合失败: {msg[:50]}", level="ERROR")

    def _on_thread_finished(self) -> None:
        self._btn_mix.setEnabled(True)
        self._btn_mix.setText("开始混合")

    def _on_open_in_train(self) -> None:
        if not self._last_yaml:
            ToastNotification.show_message(
                "当前还没有可用的混合数据集。",
                level="WARN",
            )
            return

        try:
            from PySide6.QtWidgets import QApplication

            for widget in QApplication.topLevelWidgets():
                if hasattr(widget, "_layout_manager"):
                    layout_manager = widget._layout_manager
                    train_page = layout_manager._get_page("train")
                    if train_page and hasattr(train_page, "_data_yaml_path"):
                        train_page._data_yaml_path = self._last_yaml
                        if hasattr(train_page, "_dataset_lbl"):
                            train_page._dataset_lbl.setText(Path(self._last_yaml).name)
                            train_page._dataset_lbl.setToolTip(self._last_yaml)
                        layout_manager.switch_page("train")
                        if hasattr(widget, "nav_bar"):
                            widget.nav_bar.set_page("train")
                        ToastNotification.show_message(
                            "已切换到训练页，并填入混合后的数据集。",
                            level="OK",
                        )
                        return
        except Exception as exc:
            logger.warning("跳转到训练页失败: %s", exc)

        ToastNotification.show_message(
            f"混合后的 YAML 路径: {self._last_yaml}",
            level="INFO",
        )


install_dataset_mix_page_sections(DatasetMixPage)


__all__ = ["DatasetMixPage"]
