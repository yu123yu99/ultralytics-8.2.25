#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""注意力模块配置页面。"""
from __future__ import annotations

import logging

from PySide6.QtWidgets import QWidget

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.widgets.attention_page_helpers import parse_layer_expression
from yolov8.gui.widgets.attention_page_sections import (
    ATTENTION_MODULES,
    install_attention_page_sections,
)
from yolov8.gui.widgets.toast_notification import ToastNotification

logger = logging.getLogger(__name__)


class AttentionPage(QWidget):
    """注意力模块配置与校验页面。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._config = GUIConfigManager()
        self._build_ui()
        self._load_current_config()

    def _update_combo_state(self, enabled: bool) -> None:
        self._combo_type.setEnabled(enabled)
        self._fusion_combo.setEnabled(enabled)
        self._layer_edit.setEnabled(enabled)

    def _load_current_config(self) -> None:
        """读取 ``model.attention`` 并回填到界面。"""
        try:
            cfg = self._config.get("model.attention", default=[])
            if isinstance(cfg, list):
                for item in cfg:
                    key = item if isinstance(item, str) else item.get("name", "")
                    if key in self._checkboxes:
                        self._checkboxes[key].setChecked(True)
            elif isinstance(cfg, str):
                for key in [part.strip() for part in cfg.split(",") if part.strip()]:
                    if key in self._checkboxes:
                        self._checkboxes[key].setChecked(True)
            elif isinstance(cfg, dict) and "combination_type" in cfg:
                self._combo_mode_chk.setChecked(True)
                combo_value = cfg.get("combination_type", "serial")
                combo_index = self._combo_type.findData(combo_value)
                if combo_index >= 0:
                    self._combo_type.setCurrentIndex(combo_index)

                fusion_value = cfg.get("fusion", "add")
                fusion_index = self._fusion_combo.findData(fusion_value)
                if fusion_index >= 0:
                    self._fusion_combo.setCurrentIndex(fusion_index)

                layers = cfg.get("layers", [])
                if isinstance(layers, list):
                    self._layer_edit.setText(",".join(str(x) for x in layers))

                modules = cfg.get("modules", [])
                if isinstance(modules, list):
                    for module in modules:
                        if module in self._checkboxes:
                            self._checkboxes[module].setChecked(True)
        except Exception as exc:
            logger.debug("加载注意力配置失败: %s", exc)

    def _build_attention_config(self):
        """从当前界面状态构建注意力配置对象。"""
        selected = [key for key, checkbox in self._checkboxes.items() if checkbox.isChecked()]
        if not selected:
            return []

        if self._combo_mode_chk.isChecked():
            layers = parse_layer_expression(self._layer_edit.text().strip())
            return {
                "modules": selected,
                "combination_type": self._combo_type.currentData() or self._combo_type.currentText(),
                "fusion": self._fusion_combo.currentData() or self._fusion_combo.currentText(),
                "layers": layers or [4, 6, 8],
            }

        return selected

    def _set_validation_status(self, text: str, object_name: str) -> None:
        self._validate_lbl.setText(text)
        self._validate_lbl.setStyleSheet("")
        self._validate_lbl.setObjectName(object_name)
        self._validate_lbl.style().unpolish(self._validate_lbl)
        self._validate_lbl.style().polish(self._validate_lbl)

    def _on_validate(self) -> None:
        try:
            from yolov8.attention_modules.manager import validate_attention_config

            cfg = self._build_attention_config()
            is_valid, error_msg = validate_attention_config(cfg)
            if is_valid:
                self._set_validation_status("配置校验通过。", "StatusSuccessLabel")
            else:
                self._set_validation_status(
                    f"配置校验失败: {error_msg}",
                    "StatusErrorLabel",
                )
        except Exception as exc:
            self._set_validation_status(f"校验异常: {exc}", "StatusErrorLabel")

    def _on_write(self) -> None:
        cfg = self._build_attention_config()
        if not cfg:
            ToastNotification.show_message(
                "请至少选择一个注意力模块。",
                level="WARN",
            )
            return

        try:
            from yolov8.attention_modules.manager import validate_attention_config

            is_valid, error_msg = validate_attention_config(cfg)
            if not is_valid:
                ToastNotification.show_message(
                    f"配置校验失败: {error_msg}",
                    level="ERROR",
                )
                return
        except Exception:
            logger.debug("注意力配置校验工具不可用。", exc_info=True)

        self._config.set("model.attention", cfg)
        self._config.save()
        selected = [key for key, checkbox in self._checkboxes.items() if checkbox.isChecked()]
        ToastNotification.show_message(
            f"注意力配置已保存: {', '.join(selected)}",
            level="OK",
        )

    def _on_visualize(self) -> None:
        """打开注意力热力图可视化窗口。"""
        try:
            from yolov8.gui.dialogs.attention_visualizer_dialog import (
                AttentionVisualizerDialog,
            )

            dialog = AttentionVisualizerDialog(parent=self)
            dialog.exec()
        except Exception as exc:
            ToastNotification.show_message(
                f"无法打开可视化窗口: {exc}",
                level="ERROR",
            )

    def _on_clear(self) -> None:
        for checkbox in self._checkboxes.values():
            checkbox.setChecked(False)
        self._combo_mode_chk.setChecked(False)
        self._set_validation_status("", "MutedText")
        self._config.set("model.attention", [])
        self._config.save()
        ToastNotification.show_message(
            "注意力配置已清空。",
            level="INFO",
        )


install_attention_page_sections(AttentionPage)


__all__ = ["AttentionPage", "ATTENTION_MODULES"]
