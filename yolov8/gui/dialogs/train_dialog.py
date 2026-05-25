#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
训练配置对话框 (TrainDialog)

允许用户在 UI 中直接修改并启动训练任务。
所有默认值均从 config.yaml 读取，用户提交后通过 GUIConfigManager 写回。
"""
from __future__ import annotations

from PySide6.QtCore    import Qt
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel,
    QGroupBox, QFormLayout, QSpinBox, QDoubleSpinBox,
    QComboBox, QCheckBox, QPushButton, QSpacerItem, QSizePolicy
)

from yolov8.config.config_utils import GUIConfigManager


class TrainDialog(QDialog):
    """训练超参数配置对话框。"""

    def __init__(self, parent=None, **kwargs) -> None:
        super().__init__(parent)
        self._config = GUIConfigManager()
        self.config = self._config
        self.setWindowTitle("训练配置")
        self.setMinimumWidth(420)
        self.setModal(True)
        self._build_ui()
        self._load_defaults()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        # 标题
        title = QLabel("Training Configuration")
        title.setObjectName("CardTitleAccent")
        root.addWidget(title)

        # ─── 基础参数 ────────────────────────────
        basic_grp = QGroupBox("基础参数")
        basic_form = QFormLayout(basic_grp)
        basic_form.setSpacing(8)

        self._epochs_spin  = QSpinBox(); self._epochs_spin.setRange(1,   1000)
        self._batch_spin   = QSpinBox(); self._batch_spin.setRange(1,    512)
        self._workers_spin = QSpinBox(); self._workers_spin.setRange(0,  64)
        self._lr_box       = QDoubleSpinBox(); self._lr_box.setDecimals(5); self._lr_box.setRange(1e-6, 1.0)

        self._optimizer_combo = QComboBox()
        self._optimizer_combo.addItems(["SGD", "Adam", "AdamW", "RMSProp"])

        self._device_combo = QComboBox()
        self._device_combo.addItems(["auto", "cpu", "cuda:0", "cuda:1"])

        self._amp_check = QCheckBox("启用 AMP 混合精度")

        basic_form.addRow("Epochs:",    self._epochs_spin)
        basic_form.addRow("Batch Size:", self._batch_spin)
        basic_form.addRow("Workers:",   self._workers_spin)
        basic_form.addRow("Optimizer:", self._optimizer_combo)
        basic_form.addRow("学习率:",    self._lr_box)
        basic_form.addRow("Device:",    self._device_combo)
        basic_form.addRow("",           self._amp_check)
        root.addWidget(basic_grp)

        # ─── 按钮 ─────────────────────────────────
        btn_row = QHBoxLayout()
        btn_row.addSpacerItem(QSpacerItem(0,0, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum))
        btn_cancel = QPushButton("Cancel")
        btn_cancel.setObjectName("BtnSecondary")
        btn_cancel.clicked.connect(self.reject)
        btn_cancel.setCursor(Qt.CursorShape.PointingHandCursor)

        btn_start = QPushButton("Start Training")
        btn_start.setObjectName("BtnPrimary")
        btn_start.clicked.connect(self.start_training)
        btn_start.setCursor(Qt.CursorShape.PointingHandCursor)

        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(btn_start)
        root.addLayout(btn_row)

    def _load_defaults(self) -> None:
        """从 config.yaml 读取默认值填充控件。"""
        self._epochs_spin.setValue(self._config.get("training.epochs",       30))
        self._batch_spin.setValue( self._config.get("training.batch_size",   16))
        self._workers_spin.setValue(self._config.get("training.workers",     8))
        self._lr_box.setValue(      self._config.get("training.learning_rate",0.01))
        self._amp_check.setChecked( self._config.get("training.amp",         True))

        optimizer = self._config.get("training.optimizer", "SGD")
        idx = self._optimizer_combo.findText(optimizer)
        if idx >= 0:
            self._optimizer_combo.setCurrentIndex(idx)

        device = self._config.get("training.device", "auto")
        idx = self._device_combo.findText(device)
        if idx >= 0:
            self._device_combo.setCurrentIndex(idx)

    def get_config(self, key: str, default=None):
        return self._config.get(key, default)

    def validate_config(self) -> bool:
        return (
            self._epochs_spin.value() > 0
            and self._batch_spin.value() > 0
            and self._workers_spin.value() >= 0
            and self._lr_box.value() > 0
        )

    def load_config(self, _config_file: str | None = None) -> None:
        self._load_defaults()

    def save_config(self, _config_file: str | None = None) -> None:
        self._on_start()

    def start_training(self) -> None:
        if not self.validate_config():
            return
        self._on_start()

    def _on_start(self) -> None:
        """将用户修改写回 config.yaml，然后关闭对话框。"""
        self._config.set("training.epochs",        self._epochs_spin.value())
        self._config.set("training.batch_size",    self._batch_spin.value())
        self._config.set("training.workers",       self._workers_spin.value())
        self._config.set("training.learning_rate", self._lr_box.value())
        self._config.set("training.optimizer",     self._optimizer_combo.currentText())
        self._config.set("training.device",        self._device_combo.currentText())
        self._config.set("training.amp",           self._amp_check.isChecked())
        self._config.save()
        self.accept()
