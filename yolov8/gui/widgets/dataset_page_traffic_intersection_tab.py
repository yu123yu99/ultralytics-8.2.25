#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Traffic intersection dataset source configuration tab."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from yolov8.gui.widgets.gui_defaults import get_gui_int_default
from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.gui.widgets.ui_components import muted_label, primary_button, secondary_button, section_title


TRAFFIC_CONFIG_ENV = "TRAFFIC_INTERSECTION_CONFIG"
SOURCE_LABELS = {
    "bdd100k": "BDD100K / nuImages",
    "ua_detrac": "UA-DETRAC",
    "dawn": "DAWN",
    "acdc": "ACDC",
}


def _traffic_default_int(key: str) -> int:
    return get_gui_int_default(f"dataset_page_traffic.{key}")


def _traffic_preview(text: object, max_chars_key: str) -> str:
    value = str(text)
    max_chars = max(1, _traffic_default_int(max_chars_key))
    if len(value) <= max_chars:
        return value
    return f"{value[:max_chars]}..."


def _traffic_duration_name(level: str) -> str:
    return {
        "OK": "success",
        "ERROR": "error",
        "WARN": "warning",
        "INFO": "info",
    }.get(str(level).upper(), "info")


def _show_traffic_toast(
    message: str, level: str, duration_name: str | None = None
) -> None:
    ToastNotification.show_message(
        message,
        level=level,
        duration_ms=_traffic_default_int(
            f"toast_{duration_name or _traffic_duration_name(level)}_duration_ms"
        ),
    )


def _project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def resolve_traffic_config_path(project_root: str | Path | None = None) -> Path:
    root = Path(project_root) if project_root is not None else _project_root()
    configured = str(os.environ.get(TRAFFIC_CONFIG_ENV, "") or "").strip()
    if configured:
        path = Path(configured)
        return path if path.is_absolute() else (root / path).resolve()
    return root / "tools" / "traffic_intersection" / "intersection_dataset_config.yaml"


def _config_base_dir(config_path: Path) -> Path:
    resolved = config_path.resolve()
    if resolved.parent.name == "traffic_intersection" and resolved.parent.parent.name == "tools":
        return resolved.parents[2]
    return resolved.parent


def _resolve_config_path(config_path: Path, raw_path: object) -> Path:
    expanded = os.path.expandvars(str(raw_path or "")).strip()
    path = Path(expanded)
    if path.is_absolute():
        return path
    return (_config_base_dir(config_path) / path).resolve()


def _portable_config_path(config_path: Path, raw_path: str) -> str:
    text = str(raw_path or "").strip()
    if not text:
        return ""
    path = Path(os.path.expandvars(text))
    if not path.is_absolute():
        return text.replace("\\", "/")
    base_dir = _config_base_dir(config_path)
    try:
        return path.resolve().relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        return str(path)


def _load_payload(config_path: Path) -> dict[str, Any]:
    if not config_path.is_file():
        raise FileNotFoundError(f"未找到交通路口数据集配置: {config_path}")
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    payload.setdefault("dataset_name", "traffic_intersection_v1")
    payload.setdefault("output_root", "datasets/traffic_intersection_v1")
    payload.setdefault("target_classes", [])
    payload.setdefault("sources", {})
    return payload


def _source_status(config_path: Path, root_text: str, enabled: bool) -> tuple[str, str]:
    if not root_text.strip():
        return "未配置", "StatusWarningLabel"
    resolved = _resolve_config_path(config_path, root_text)
    if resolved.is_dir():
        return ("已启用" if enabled else "可用未启用"), (
            "StatusSuccessLabel" if enabled else "MutedText"
        )
    return ("启用但缺失" if enabled else "路径缺失"), (
        "StatusErrorLabel" if enabled else "StatusWarningLabel"
    )


def _set_status_label(label: QLabel, text: str, object_name: str) -> None:
    label.setText(text)
    label.setObjectName(object_name)
    label.style().unpolish(label)
    label.style().polish(label)


def _build_traffic_intersection_tab(self) -> QWidget:
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(10, 10, 10, 10)
    layout.setSpacing(10)

    header = QHBoxLayout()
    header.addWidget(section_title("交通路口数据源", parent=widget))
    header.addStretch()
    self._traffic_refresh_btn = secondary_button("刷新状态", width=90, parent=widget)
    self._traffic_refresh_btn.clicked.connect(self._traffic_refresh_sources)
    header.addWidget(self._traffic_refresh_btn)
    self._traffic_save_btn = primary_button("保存配置", width=90, parent=widget)
    self._traffic_save_btn.clicked.connect(self._traffic_save_config)
    header.addWidget(self._traffic_save_btn)
    layout.addLayout(header)

    layout.addWidget(
        muted_label(
            "在这里启用或关闭交通路口构建数据源。只有路径存在且开关启用的数据源会参与后续构建。",
            word_wrap=True,
            parent=widget,
        )
    )

    self._traffic_config_label = muted_label("", parent=widget)
    layout.addWidget(self._traffic_config_label)

    output_row = QHBoxLayout()
    output_row.addWidget(QLabel("输出目录", widget))
    self._traffic_output_edit = QLineEdit(widget)
    self._traffic_output_edit.setPlaceholderText("datasets/traffic_intersection_v1")
    output_row.addWidget(self._traffic_output_edit, 1)
    layout.addLayout(output_row)

    grid_frame = QFrame(widget)
    grid_frame.setObjectName("Card")
    grid = QGridLayout(grid_frame)
    grid.setContentsMargins(10, 10, 10, 10)
    grid.setHorizontalSpacing(8)
    grid.setVerticalSpacing(8)
    for column, text in enumerate(("启用", "数据源", "路径", "状态", "")):
        label = muted_label(text, parent=grid_frame)
        label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        grid.addWidget(label, 0, column)
    layout.addWidget(grid_frame)

    self._traffic_sources_grid = grid
    self._traffic_source_rows: dict[str, dict[str, Any]] = {}
    self._traffic_status_label = muted_label("", parent=widget)
    layout.addWidget(self._traffic_status_label)
    layout.addStretch(1)

    self._traffic_refresh_sources()
    return widget


def _traffic_refresh_sources(self) -> None:
    config_path = resolve_traffic_config_path()
    self._traffic_config_path = config_path
    self._traffic_config_label.setText(f"配置文件：{config_path}")
    try:
        payload = _load_payload(config_path)
    except Exception as exc:
        self._traffic_source_rows = {}
        self._traffic_output_edit.setText("")
        self._traffic_status_label.setText(str(exc))
        _show_traffic_toast(_traffic_preview(exc, "toast_error_message_max_chars"), "ERROR")
        return

    self._traffic_payload = payload
    self._traffic_output_edit.setText(str(payload.get("output_root", "") or ""))
    grid = self._traffic_sources_grid
    while grid.count() > 5:
        item = grid.takeAt(5)
        widget = item.widget()
        if widget is not None:
            widget.deleteLater()

    rows: dict[str, dict[str, Any]] = {}
    for row_index, (source_name, source_payload) in enumerate(dict(payload.get("sources", {}) or {}).items(), start=1):
        normalized_source_payload = dict(source_payload or {})
        enabled = bool(normalized_source_payload.get("enabled", True))
        root_text = str(normalized_source_payload.get("root", "") or "")

        enabled_box = QCheckBox(grid.parentWidget())
        enabled_box.setChecked(enabled)
        enabled_box.stateChanged.connect(lambda _state=0: self._traffic_update_statuses())
        grid.addWidget(enabled_box, row_index, 0)

        name_label = QLabel(SOURCE_LABELS.get(source_name, source_name), grid.parentWidget())
        name_label.setToolTip(source_name)
        name_label.setObjectName("FormLabel")
        grid.addWidget(name_label, row_index, 1)

        path_edit = QLineEdit(root_text, grid.parentWidget())
        path_edit.setPlaceholderText("选择或输入数据源目录")
        path_edit.textChanged.connect(lambda _text="": self._traffic_update_statuses())
        grid.addWidget(path_edit, row_index, 2)

        status_label = QLabel(grid.parentWidget())
        grid.addWidget(status_label, row_index, 3)

        browse_button = QPushButton("浏览", grid.parentWidget())
        browse_button.setObjectName("BtnSecondary")
        browse_button.setCursor(Qt.CursorShape.PointingHandCursor)
        browse_button.clicked.connect(lambda _checked=False, name=source_name: self._traffic_browse_source(name))
        grid.addWidget(browse_button, row_index, 4)

        rows[source_name] = {
            "enabled": enabled_box,
            "path": path_edit,
            "status": status_label,
            "payload": normalized_source_payload,
        }

    self._traffic_source_rows = rows
    self._traffic_update_statuses()


def _traffic_update_statuses(self) -> None:
    config_path = getattr(self, "_traffic_config_path", resolve_traffic_config_path())
    enabled_total = 0
    missing_enabled: list[str] = []
    available_total = 0
    for source_name, row in dict(getattr(self, "_traffic_source_rows", {}) or {}).items():
        enabled = row["enabled"].isChecked()
        root_text = row["path"].text().strip()
        status_text, object_name = _source_status(config_path, root_text, enabled)
        _set_status_label(row["status"], status_text, object_name)
        if _resolve_config_path(config_path, root_text).is_dir():
            available_total += 1
        if enabled:
            enabled_total += 1
            if status_text == "启用但缺失":
                missing_enabled.append(SOURCE_LABELS.get(source_name, source_name))
    if missing_enabled:
        _set_status_label(
            self._traffic_status_label,
            "需要处理：启用的数据源路径不存在：" + "、".join(missing_enabled),
            "StatusErrorLabel",
        )
    else:
        _set_status_label(
            self._traffic_status_label,
            f"可用数据源 {available_total} 个，当前启用 {enabled_total} 个。",
            "MutedText",
        )


def _traffic_browse_source(self, source_name: str) -> None:
    row = dict(getattr(self, "_traffic_source_rows", {}) or {}).get(source_name)
    if not row:
        return
    current = row["path"].text().strip()
    config_path = getattr(self, "_traffic_config_path", resolve_traffic_config_path())
    start_dir = str(_resolve_config_path(config_path, current)) if current else str(_config_base_dir(config_path))
    selected = QFileDialog.getExistingDirectory(self, "选择交通数据源目录", start_dir)
    if selected:
        row["path"].setText(_portable_config_path(config_path, selected))
        row["enabled"].setChecked(True)
        self._traffic_update_statuses()


def _traffic_save_config(self) -> None:
    config_path = getattr(self, "_traffic_config_path", resolve_traffic_config_path())
    payload = dict(getattr(self, "_traffic_payload", {}) or _load_payload(config_path))
    payload["output_root"] = _portable_config_path(config_path, self._traffic_output_edit.text().strip())
    sources = dict(payload.get("sources", {}) or {})
    enabled_names: list[str] = []
    missing_enabled: list[str] = []

    for source_name, row in dict(getattr(self, "_traffic_source_rows", {}) or {}).items():
        source_payload = dict(sources.get(source_name, row.get("payload", {})) or {})
        enabled = row["enabled"].isChecked()
        root_text = _portable_config_path(config_path, row["path"].text().strip())
        source_payload["enabled"] = enabled
        source_payload["root"] = root_text
        sources[source_name] = source_payload
        if enabled:
            enabled_names.append(SOURCE_LABELS.get(source_name, source_name))
            if not _resolve_config_path(config_path, root_text).is_dir():
                missing_enabled.append(SOURCE_LABELS.get(source_name, source_name))

    if not enabled_names:
        _show_traffic_toast("至少需要启用一个交通数据源。", "WARN")
        return
    if missing_enabled:
        _show_traffic_toast("启用的数据源路径不存在：" + "、".join(missing_enabled), "WARN")
        self._traffic_update_statuses()
        return

    payload["sources"] = sources
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8")
    self._traffic_payload = payload
    self._traffic_update_statuses()
    _show_traffic_toast("交通路口数据源配置已保存。", "OK")


def install_dataset_page_traffic_intersection_tab(dataset_page_cls) -> None:
    for fn in [
        _build_traffic_intersection_tab,
        _traffic_refresh_sources,
        _traffic_update_statuses,
        _traffic_browse_source,
        _traffic_save_config,
    ]:
        setattr(dataset_page_cls, fn.__name__, fn)


__all__ = [
    "install_dataset_page_traffic_intersection_tab",
    "resolve_traffic_config_path",
]
