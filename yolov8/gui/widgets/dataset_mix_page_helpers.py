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

_BG = "#0A0E1A"
_SURF = "#131B2E"
_BORDER = "#1A2035"
_CYAN = "#00E5FF"
_ERROR = "#EF4444"
_MUTED = "#6B7280"
_PRI = "#E2E8F0"


def _btn_style(color: str) -> str:
    return (
        f"QPushButton {{ background: {color}22; border: 1px solid {color}55; "
        f"border-radius: 4px; color: {color}; font-size: 11px; font-weight: 600; "
        "padding: 6px 12px; min-height: 18px; }}"
        f"QPushButton:hover {{ background: {color}44; }}"
    )


def _group_style(color: str) -> str:
    return (
        f"QGroupBox {{ color: #9CA3AF; font-size: 11px; font-weight: 600; "
        f"border: 1px solid {color}44; border-radius: 8px; margin-top: 8px; padding: 10px; "
        f"background: #0F1629; }}"
        f"QGroupBox::title {{ subcontrol-origin: margin; left: 10px; color: {color}; }}"
    )


def _spin_style() -> str:
    return (
        "QSpinBox { background: #0A0E1A; color: #E2E8F0; "
        "border: 1px solid #1A2035; border-radius: 4px; padding: 2px 4px; "
        "font-size: 11px; }"
    )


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
        self.setObjectName("Card")
        self.setStyleSheet(
            f"""
            QFrame {{
                background: {_SURF};
                border: 1px solid {_BORDER};
                border-radius: 8px;
                padding: 4px;
            }}
        """
        )
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(10)

        self._idx_lbl = QLabel(f"#{self._index + 1}")
        self._idx_lbl.setStyleSheet(
            f"color: {_CYAN}; font-weight: bold; font-size: 12px;"
        )
        self._idx_lbl.setFixedWidth(26)
        layout.addWidget(self._idx_lbl)

        self._path_lbl = QLabel("未选择 data.yaml")
        self._path_lbl.setStyleSheet(f"color: {_MUTED}; font-size: 11px;")
        self._path_lbl.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        layout.addWidget(self._path_lbl, 1)

        btn_pick = QPushButton("浏览")
        apply_action_button_metrics(btn_pick, fixed_width=80)
        btn_pick.setStyleSheet(_btn_style(_CYAN))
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
        self._weight_spin.setStyleSheet(
            f"""
            QDoubleSpinBox {{
                background: {_BG}; color: {_PRI};
                border: 1px solid {_BORDER}; border-radius: 4px;
                padding: 2px 4px; font-size: 11px;
            }}
            QDoubleSpinBox:focus {{ border-color: {_CYAN}; }}
        """
        )
        layout.addWidget(self._weight_spin)

        btn_remove = QPushButton("移除")
        apply_action_button_metrics(btn_remove, fixed_width=60)
        btn_remove.setStyleSheet(_btn_style(_ERROR))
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
            self._path_lbl.setStyleSheet(f"color: {_PRI}; font-size: 11px;")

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
    "_btn_style",
    "_group_style",
    "_spin_style",
]
