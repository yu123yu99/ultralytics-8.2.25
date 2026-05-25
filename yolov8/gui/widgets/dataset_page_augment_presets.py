#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DatasetPage augmentation preset actions."""

from __future__ import annotations

import sys


def _augment_tabs_facade():
    module = sys.modules.get("yolov8.gui.widgets.dataset_page_augment_tabs")
    if module is None:
        from yolov8.gui.widgets import dataset_page_augment_tabs as module
    return module


def _current_augmentation_preset_payload(self) -> dict:
    return {
        "task_type": str(self._a_task_type_combo.currentData() or "detect"),
        "strategies": {
            "flip_h": self._aug_flip_h.isChecked(),
            "flip_v": self._aug_flip_v.isChecked(),
            "rotate": self._aug_rotate.isChecked(),
            "bright": self._aug_bright.isChecked(),
            "hsv": self._aug_hsv.isChecked(),
            "noise": self._aug_noise.isChecked(),
            "blur": self._aug_blur.isChecked(),
            "scale": self._aug_scale.isChecked(),
            "cutout": self._aug_cutout.isChecked(),
            "mosaic": self._aug_mosaic.isChecked(),
        },
        "num_per_image": self._a_num.value(),
        "copy_original": self._a_copy_orig.isChecked(),
    }


def _set_augmentation_controls_from_payload(self, payload: dict) -> None:
    strategies = dict(payload.get("strategies") or {})
    for attr_name, key in (
        ("_aug_flip_h", "flip_h"),
        ("_aug_flip_v", "flip_v"),
        ("_aug_rotate", "rotate"),
        ("_aug_bright", "bright"),
        ("_aug_hsv", "hsv"),
        ("_aug_noise", "noise"),
        ("_aug_blur", "blur"),
        ("_aug_scale", "scale"),
        ("_aug_cutout", "cutout"),
        ("_aug_mosaic", "mosaic"),
    ):
        getattr(self, attr_name).setChecked(bool(strategies.get(key, False)))
    self._a_num.setValue(max(int(payload.get("num_per_image", 3) or 3), 1))
    self._a_copy_orig.setChecked(bool(payload.get("copy_original", True)))


def _refresh_augmentation_presets(self, selected_preset_id: str = "") -> None:
    task_type = str(self._a_task_type_combo.currentData() or "detect")
    current_id = selected_preset_id or str(self._a_preset_combo.currentData() or "")
    presets = _augment_tabs_facade().list_dataset_augmentation_presets(task_type=task_type)
    self._a_preset_combo.blockSignals(True)
    self._a_preset_combo.clear()
    self._a_preset_combo.addItem("请选择预设", "")
    selected_index = 0
    for idx, item in enumerate(presets, start=1):
        self._a_preset_combo.addItem(item.name, item.preset_id)
        if item.preset_id == current_id:
            selected_index = idx
    self._a_preset_combo.setCurrentIndex(selected_index)
    self._a_preset_combo.blockSignals(False)
    self._a_preset_status.setText(f"当前任务共加载 {len(presets)} 个增强预设。")


def _save_augmentation_preset(self) -> None:
    payload = self._current_augmentation_preset_payload()
    name = self._a_preset_name_edit.text().strip() or self._a_preset_combo.currentText().strip()
    if not name or name == "请选择预设":
        _augment_tabs_facade().ToastNotification.show_message("请先填写预设名称。", level="WARN")
        return
    record = _augment_tabs_facade().save_dataset_augmentation_preset(
        name,
        preset_id=str(self._a_preset_combo.currentData() or ""),
        task_type=payload["task_type"],
        strategies=payload["strategies"],
        num_per_image=payload["num_per_image"],
        copy_original=payload["copy_original"],
        note="由数据集增强预设中心保存",
    )
    self._a_preset_name_edit.setText(record.name)
    self._refresh_augmentation_presets(record.preset_id)
    self._a_preset_status.setText(f"预设已保存：{record.name}")
    self._a_log.setPlainText(
        "\n".join(
            [
                "增强策略预设中心",
                f"任务类型：{record.task_type}",
                f"预设名称：{record.name}",
                f"摘要：{record.summary}",
            ]
        )
    )
    _augment_tabs_facade().ToastNotification.show_message("增强预设已保存。", level="OK")


def _apply_augmentation_preset(self) -> None:
    preset_id = str(self._a_preset_combo.currentData() or "")
    if not preset_id:
        _augment_tabs_facade().ToastNotification.show_message("请先选择一个增强预设。", level="WARN")
        return
    presets = {item.preset_id: item for item in _augment_tabs_facade().list_dataset_augmentation_presets()}
    record = presets.get(preset_id)
    if record is None:
        _augment_tabs_facade().ToastNotification.show_message("未找到选中的增强预设。", level="ERROR")
        return
    task_index = self._a_task_type_combo.findData(record.task_type)
    if task_index >= 0:
        self._a_task_type_combo.setCurrentIndex(task_index)
    self._set_augmentation_controls_from_payload(
        {
            "strategies": record.strategies,
            "num_per_image": record.num_per_image,
            "copy_original": record.copy_original,
        }
    )
    self._a_preset_name_edit.setText(record.name)
    self._a_preset_status.setText(f"已套用预设：{record.name}")
    self._a_log.setPlainText(
        "\n".join(
            [
                "增强策略预设中心",
                f"已套用：{record.name}",
                f"任务类型：{record.task_type}",
                f"摘要：{record.summary}",
            ]
        )
    )
    _augment_tabs_facade().ToastNotification.show_message("增强预设已套用。", level="OK")


def _compare_augmentation_preset(self) -> None:
    preset_id = str(self._a_preset_combo.currentData() or "")
    if not preset_id:
        _augment_tabs_facade().ToastNotification.show_message("请先选择一个增强预设。", level="WARN")
        return
    payload = self._current_augmentation_preset_payload()
    result = _augment_tabs_facade().compare_dataset_augmentation_preset(
        preset_id,
        current_strategies=payload["strategies"],
        current_num_per_image=payload["num_per_image"],
        current_copy_original=payload["copy_original"],
    )
    lines = [
        "增强策略预设对比",
        f"预设名称：{result.preset_name}",
        f"任务类型：{result.task_type}",
        f"摘要：{result.summary}",
        "",
        "仅预设开启：",
    ]
    lines.extend([f"- {item}" for item in result.enabled_only_in_preset] or ["- 无"])
    lines.extend(["", "仅当前配置开启："])
    lines.extend([f"- {item}" for item in result.enabled_only_in_current] or ["- 无"])
    lines.extend(["", "参数差异："])
    lines.extend([f"- {item}" for item in result.changed_values] or ["- 无"])
    self._a_log.setPlainText("\n".join(lines))
    self._a_preset_status.setText(result.summary)
