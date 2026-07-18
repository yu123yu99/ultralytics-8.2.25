#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generic dataset registry tab for DatasetPage."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.widgets.gui_defaults import get_gui_int_default
from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.gui.widgets.ui_components import create_data_table, muted_label, primary_button, secondary_button, section_title
from yolov8.utils.dataset_registry import (
    DatasetRegistryRecord,
    list_dataset_registry,
    register_dataset,
    resolve_active_dataset_config,
    resolve_dataset_registry_path,
    set_active_dataset,
    validate_dataset_config,
)


TASK_TYPES = ("detect", "segment", "pose", "classify", "obb")


def _generic_registry_default_int(key: str) -> int:
    return get_gui_int_default(f"dataset_page_generic_registry.{key}")


def _generic_registry_duration_name(level: str) -> str:
    return {
        "OK": "success",
        "ERROR": "error",
        "WARN": "warning",
        "INFO": "info",
    }.get(str(level).upper(), "info")


def _show_generic_registry_toast(
    message: str, level: str, duration_name: str | None = None
) -> None:
    ToastNotification.show_message(
        message,
        level=level,
        duration_ms=_generic_registry_default_int(
            f"toast_{duration_name or _generic_registry_duration_name(level)}_duration_ms"
        ),
    )


def _record_status(record: DatasetRegistryRecord) -> tuple[str, str]:
    if record.valid:
        return "可用", "#34D399"
    if record.issues:
        return "需检查", "#F59E0B"
    return "未验证", "#9CA3AF"


def _selected_generic_dataset_record(self) -> DatasetRegistryRecord | None:
    table = getattr(self, "_generic_dataset_table", None)
    records = list(getattr(self, "_generic_dataset_records", []) or [])
    if table is None:
        return None
    row = table.currentRow()
    if row < 0 or row >= len(records):
        return None
    return records[row]


def _build_generic_dataset_tab(self) -> QWidget:
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(10, 10, 10, 10)
    layout.setSpacing(10)

    header = QHBoxLayout()
    header.addWidget(section_title("通用数据集", parent=widget))
    header.addStretch()
    self._generic_dataset_refresh_btn = secondary_button("刷新", width=72, parent=widget)
    self._generic_dataset_refresh_btn.clicked.connect(self._generic_dataset_refresh)
    header.addWidget(self._generic_dataset_refresh_btn)
    self._generic_dataset_active_btn = primary_button("设为默认", width=90, parent=widget)
    self._generic_dataset_active_btn.clicked.connect(self._generic_dataset_set_active)
    header.addWidget(self._generic_dataset_active_btn)
    layout.addLayout(header)

    layout.addWidget(
        muted_label(
            "注册任意 YOLO data.yaml 或分类数据集目录后，可把它设为训练、验证、MLOps 共用的默认数据集。",
            word_wrap=True,
            parent=widget,
        )
    )
    self._generic_dataset_registry_label = muted_label("", parent=widget)
    layout.addWidget(self._generic_dataset_registry_label)

    form_row = QHBoxLayout()
    form_row.setSpacing(8)
    self._generic_dataset_name_edit = QLineEdit(widget)
    self._generic_dataset_name_edit.setPlaceholderText("数据集名称")
    form_row.addWidget(self._generic_dataset_name_edit, 1)

    self._generic_dataset_task_combo = QComboBox(widget)
    self._generic_dataset_task_combo.addItems(TASK_TYPES)
    self._generic_dataset_task_combo.setFixedWidth(96)
    form_row.addWidget(self._generic_dataset_task_combo)

    self._generic_dataset_path_edit = QLineEdit(widget)
    self._generic_dataset_path_edit.setPlaceholderText("选择 data.yaml 或分类数据集目录")
    form_row.addWidget(self._generic_dataset_path_edit, 2)

    browse_button = secondary_button("浏览", width=64, parent=widget)
    browse_button.clicked.connect(self._generic_dataset_browse)
    form_row.addWidget(browse_button)

    self._generic_dataset_set_active_cb = QCheckBox("注册后设为默认", widget)
    self._generic_dataset_set_active_cb.setChecked(True)
    form_row.addWidget(self._generic_dataset_set_active_cb)

    register_button = primary_button("注册", width=72, parent=widget)
    register_button.clicked.connect(self._generic_dataset_register)
    form_row.addWidget(register_button)
    layout.addLayout(form_row)

    self._generic_dataset_table = create_data_table(
        ["名称", "任务", "路径", "类别数", "状态", "问题"],
        stretch_column=2,
        sorting=False,
    )
    self._generic_dataset_table.itemSelectionChanged.connect(self._generic_dataset_update_detail)
    layout.addWidget(self._generic_dataset_table, 2)

    self._generic_dataset_detail = muted_label("请选择或注册一个数据集。", word_wrap=True, parent=widget)
    layout.addWidget(self._generic_dataset_detail)
    self._generic_dataset_status = muted_label("", parent=widget)
    layout.addWidget(self._generic_dataset_status)

    self._generic_dataset_refresh()
    return widget


def _generic_dataset_refresh(self) -> None:
    config = GUIConfigManager()
    registry_path = resolve_dataset_registry_path(config=config)
    self._generic_dataset_registry_label.setText(f"注册表：{registry_path}")
    active = resolve_active_dataset_config(config=config)
    records = list_dataset_registry(config=config)
    self._generic_dataset_records = records

    table = self._generic_dataset_table
    table.setRowCount(0)
    active_row = -1
    for row, record in enumerate(records):
        table.insertRow(row)
        values: list[Any] = [
            record.name,
            record.task_type,
            record.data_config,
            str(record.class_count or "-"),
        ]
        for column, value in enumerate(values):
            item = QTableWidgetItem(str(value))
            item.setToolTip(str(value))
            table.setItem(row, column, item)
        status_text, status_color = _record_status(record)
        status_item = QTableWidgetItem(status_text)
        status_item.setForeground(Qt.GlobalColor.green if record.valid else Qt.GlobalColor.yellow)
        status_item.setToolTip("\n".join(record.issues))
        table.setItem(row, 4, status_item)
        issue_text = "；".join(record.issues[:2]) if record.issues else "-"
        issue_item = QTableWidgetItem(issue_text)
        issue_item.setToolTip("\n".join(record.issues))
        table.setItem(row, 5, issue_item)
        if active and record.data_config == active:
            active_row = row
            for column in range(table.columnCount()):
                item = table.item(row, column)
                if item is not None:
                    item.setBackground(Qt.GlobalColor.darkCyan)
    if active_row >= 0:
        table.selectRow(active_row)
    elif records:
        table.selectRow(0)
    self._generic_dataset_status.setText(f"已注册 {len(records)} 个数据集，当前默认：{active or '未选择'}")
    self._generic_dataset_update_detail()


def _generic_dataset_update_detail(self) -> None:
    record = _selected_generic_dataset_record(self)
    if record is None:
        self._generic_dataset_detail.setText("请选择或注册一个数据集。")
        return
    issue_text = "；".join(record.issues) if record.issues else "无"
    self._generic_dataset_detail.setText(
        f"{record.name} | {record.task_type} | {record.data_config} | 类别数：{record.class_count or '-'} | 问题：{issue_text}"
    )


def _generic_dataset_browse(self) -> None:
    task_type = self._generic_dataset_task_combo.currentText()
    current = self._generic_dataset_path_edit.text().strip()
    start_dir = str(Path(current).parent) if current else ""
    if task_type == "classify":
        path = QFileDialog.getExistingDirectory(self, "选择分类数据集目录", start_dir)
    else:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择 YOLO data.yaml",
            start_dir,
            "YAML 文件 (*.yaml *.yml)",
        )
    if not path:
        return
    self._generic_dataset_path_edit.setText(path)
    if not self._generic_dataset_name_edit.text().strip():
        self._generic_dataset_name_edit.setText(Path(path).stem)


def _generic_dataset_register(self) -> None:
    name = self._generic_dataset_name_edit.text().strip()
    data_config = self._generic_dataset_path_edit.text().strip()
    task_type = self._generic_dataset_task_combo.currentText()
    if not data_config:
        _show_generic_registry_toast("请先选择 data.yaml 或数据集目录。", "WARN")
        return
    validation = validate_dataset_config(data_config)
    if not name:
        name = Path(data_config).stem or "dataset"
        self._generic_dataset_name_edit.setText(name)

    should_set_active = self._generic_dataset_set_active_cb.isChecked() and validation.usable
    record = register_dataset(
        name=name,
        data_config=data_config,
        task_type=task_type,
        config=GUIConfigManager(),
        set_active=should_set_active,
    )
    self._generic_dataset_refresh()
    if record.valid:
        _show_generic_registry_toast(
            f"数据集已注册{'并设为默认' if should_set_active else ''}：{record.name}",
            "OK",
        )
    else:
        _show_generic_registry_toast("数据集已注册，但需要检查路径或 data.yaml 字段。", "WARN")


def _generic_dataset_set_active(self) -> None:
    record = _selected_generic_dataset_record(self)
    if record is None:
        _show_generic_registry_toast("请先选择一个已注册数据集。", "WARN")
        return
    validation = validate_dataset_config(record.data_config)
    if not validation.usable:
        _show_generic_registry_toast("当前数据集还不可用，请先修复 data.yaml 或目录路径。", "WARN")
        self._generic_dataset_refresh()
        return
    stored_path = set_active_dataset(record.data_config, name=record.name, config=GUIConfigManager())
    self._generic_dataset_refresh()
    _show_generic_registry_toast(f"默认数据集已更新：{stored_path}", "OK")


def install_dataset_page_generic_registry_tab(dataset_page_cls) -> None:
    for fn in [
        _build_generic_dataset_tab,
        _generic_dataset_refresh,
        _generic_dataset_update_detail,
        _generic_dataset_browse,
        _generic_dataset_register,
        _generic_dataset_set_active,
    ]:
        setattr(dataset_page_cls, fn.__name__, fn)


__all__ = [
    "install_dataset_page_generic_registry_tab",
]
