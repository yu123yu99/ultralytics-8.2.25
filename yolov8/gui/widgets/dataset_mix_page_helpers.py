#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DatasetMixPage 的辅助线程与控件。"""
from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
)

from yolov8.gui.widgets.control_metrics import apply_action_button_metrics
from yolov8.gui.widgets.gui_defaults import get_gui_float_default

logger = logging.getLogger(__name__)

class _MixThread(QThread):
    """后台执行数据集混合。"""

    progress_changed = Signal(int, int, str)
    finished_ok = Signal(str, str, int)
    error_occurred = Signal(str)

    def __init__(
        self,
        sources_info: list,
        output_dir: str,
        total_train: int,
        total_val: int,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("DatasetMixThread")
        self._sources_info = sources_info
        self._output_dir = output_dir
        self._total_train = total_train
        self._total_val = total_val

    def run(self) -> None:
        try:
            from yolov8.core.dataset_mixer import DatasetMixer, DatasetSource

            mixer = DatasetMixer()

            def _cb(cur, total, msg):
                self.progress_changed.emit(cur, total, msg)

            mixer.on_progress(_cb)

            sources = [
                DatasetSource(yaml_path=path, weight=weight)
                for path, weight in self._sources_info
            ]

            result = mixer.mix(
                sources=sources,
                output_dir=self._output_dir,
                total_train_count=self._total_train,
                total_val_count=self._total_val,
            )

            if result.success:
                self.finished_ok.emit(
                    result.output_yaml,
                    result.output_dir,
                    result.total_images,
                )
            else:
                self.error_occurred.emit(result.error_msg)
        except Exception as exc:
            logger.error("数据集混合线程执行失败: %s", exc, exc_info=True)
            self.error_occurred.emit(str(exc))


class _SourceRow(QFrame):
    """包含 YAML 选择和采样权重的数据源行。"""

    remove_requested = Signal(object)

    def __init__(self, index: int, parent=None) -> None:
        super().__init__(parent)
        self._index = index
        self._yaml_path = ""
        self.setObjectName("DatasetMixSourceRow")
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(10)

        self._idx_lbl = QLabel(f"#{self._index + 1}")
        self._idx_lbl.setObjectName("SectionTitle")
        self._idx_lbl.setFixedWidth(26)
        layout.addWidget(self._idx_lbl)

        self._path_lbl = QLabel("未选择 data.yaml")
        self._path_lbl.setObjectName("MutedText")
        self._path_lbl.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        layout.addWidget(self._path_lbl, 1)

        btn_pick = QPushButton("浏览")
        apply_action_button_metrics(btn_pick, fixed_width=80)
        btn_pick.setObjectName("BtnSecondary")
        btn_pick.clicked.connect(self._on_pick)
        layout.addWidget(btn_pick)

        layout.addWidget(QLabel("权重:"))
        self._weight_spin = QDoubleSpinBox()
        self._weight_spin.setRange(0.01, 99.99)
        self._weight_spin.setValue(get_gui_float_default("dataset_mix.source_default_weight"))
        self._weight_spin.setDecimals(2)
        self._weight_spin.setSingleStep(get_gui_float_default("dataset_mix.weight_step"))
        self._weight_spin.setFixedWidth(75)
        self._weight_spin.setToolTip(
            "相对权重。最终采样比例会在所有数据源之间自动归一化。"
        )
        layout.addWidget(self._weight_spin)

        btn_remove = QPushButton("移除")
        apply_action_button_metrics(btn_remove, fixed_width=60)
        btn_remove.setObjectName("BtnDanger")
        btn_remove.setToolTip("移除这个数据源")
        btn_remove.clicked.connect(lambda: self.remove_requested.emit(self))
        layout.addWidget(btn_remove)

    def _on_pick(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择 YOLO data.yaml",
            "",
            "YAML 文件 (*.yaml *.yml)",
        )
        if path:
            self._yaml_path = path
            self._path_lbl.setText(Path(path).name)
            self._path_lbl.setToolTip(path)
            self._path_lbl.setObjectName("StatusSuccessLabel")

    def set_index(self, index: int) -> None:
        self._index = index
        self._idx_lbl.setText(f"#{index + 1}")

    @property
    def yaml_path(self) -> str:
        return self._yaml_path

    @property
    def weight(self) -> float:
        return self._weight_spin.value()


__all__ = [
    "_MixThread",
    "_SourceRow",
]
