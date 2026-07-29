#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Curation-oriented tabs extracted from DatasetPage."""

from __future__ import annotations

import ast
import logging
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QStyle,
    QTextEdit,
    QVBoxLayout,
    QWidget,
    QFileDialog,
)

from yolov8.data.dataset_auto_label_config import DatasetAutoLabelSettings
from yolov8.gui.widgets.dataset_page_workers import (
    _AnalysisThread,
    _AutoLabelThread,
    _RemapThread,
)
from yolov8.gui.widgets.gui_defaults import get_gui_float_default, get_gui_int_default
from yolov8.gui.widgets.toast_notification import ToastNotification


logger = logging.getLogger(__name__)


def _dataset_curation_default_int(key: str) -> int:
    return get_gui_int_default(f"dataset_page_curation.{key}")


def _dataset_curation_preview(text: object, max_chars_key: str) -> str:
    value = str(text)
    max_chars = max(1, _dataset_curation_default_int(max_chars_key))
    if len(value) <= max_chars:
        return value
    return f"{value[:max_chars]}..."


def _dataset_curation_duration_name(level: str) -> str:
    return {
        "OK": "success",
        "ERROR": "error",
        "WARN": "warning",
        "INFO": "info",
    }.get(str(level).upper(), "info")


def _show_dataset_curation_toast(
    message: str, level: str, duration_name: str | None = None
) -> None:
    ToastNotification.show_message(
        message,
        level=level,
        duration_ms=_dataset_curation_default_int(
            f"toast_{duration_name or _dataset_curation_duration_name(level)}_duration_ms"
        ),
    )


def _build_reorder_tab(self) -> QWidget:
    """Build the class reorder tab."""
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setSpacing(8)
    layout.setContentsMargins(10, 10, 10, 10)

    dir_row = QHBoxLayout()
    dir_row.addWidget(self._lbl("数据集目录:"))
    self._ro_dir_lbl = QLabel("— 未选择 —")
    self._ro_dir_lbl.setObjectName("MutedText")
    self._ro_dir_lbl.setSizePolicy(
        QSizePolicy.Policy.Expanding,
        QSizePolicy.Policy.Preferred,
    )
    dir_row.addWidget(self._ro_dir_lbl, 1)

    btn_dir = QPushButton("浏览")
    btn_dir.setObjectName("BtnSecondary")
    btn_dir.setFixedWidth(56)
    btn_dir.setCursor(Qt.CursorShape.PointingHandCursor)
    btn_dir.clicked.connect(self._on_ro_browse)
    dir_row.addWidget(btn_dir)

    btn_load = QPushButton("载入类别")
    btn_load.setObjectName("BtnSecondary")
    btn_load.setFixedWidth(80)
    btn_load.setCursor(Qt.CursorShape.PointingHandCursor)
    btn_load.clicked.connect(self._on_load_classes)
    dir_row.addWidget(btn_load)
    layout.addLayout(dir_row)

    hint = QLabel(
        "拖拽列表项或使用上下移动按钮调整类别顺序。"
        "应用后会自动备份 data.yaml 并重映射标注文件中的 class_id。"
    )
    hint.setWordWrap(True)
    hint.setObjectName("MutedText")
    layout.addWidget(hint)

    list_row = QHBoxLayout()
    self._ro_list = QListWidget()
    self._ro_list.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
    self._ro_list.setDefaultDropAction(Qt.DropAction.MoveAction)
    self._ro_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    self._ro_list.model().rowsMoved.connect(lambda *_: self._update_list_indices())
    list_row.addWidget(self._ro_list, 1)

    btn_col = QVBoxLayout()
    btn_col.setSpacing(6)

    self._ro_btn_up = QPushButton("↑ 上移")
    self._ro_btn_up.setObjectName("BtnSecondary")
    self._ro_btn_up.setFixedWidth(76)
    self._ro_btn_up.setCursor(Qt.CursorShape.PointingHandCursor)
    self._ro_btn_up.clicked.connect(self._on_class_move_up)
    btn_col.addWidget(self._ro_btn_up)

    self._ro_btn_down = QPushButton("↓ 下移")
    self._ro_btn_down.setObjectName("BtnSecondary")
    self._ro_btn_down.setFixedWidth(76)
    self._ro_btn_down.setCursor(Qt.CursorShape.PointingHandCursor)
    self._ro_btn_down.clicked.connect(self._on_class_move_down)
    btn_col.addWidget(self._ro_btn_down)
    btn_col.addStretch()

    btn_reset = QPushButton("↺ 重置")
    btn_reset.setObjectName("BtnSecondary")
    btn_reset.setFixedWidth(76)
    btn_reset.setCursor(Qt.CursorShape.PointingHandCursor)
    btn_reset.clicked.connect(self._on_load_classes)
    btn_col.addWidget(btn_reset)

    list_row.addLayout(btn_col)
    layout.addLayout(list_row, 1)

    self._ro_log = QTextEdit()
    self._ro_log.setReadOnly(True)
    self._ro_log.setMaximumHeight(110)
    self._ro_log.setObjectName("CodeDisplay")
    self._ro_log.setPlaceholderText("操作日志将在这里显示…")
    layout.addWidget(self._ro_log)

    apply_row = QHBoxLayout()
    apply_row.addStretch()
    self._ro_apply_btn = QPushButton("✅ 应用重排")
    self._ro_apply_btn.setObjectName("BtnPrimary")
    self._ro_apply_btn.setCursor(Qt.CursorShape.PointingHandCursor)
    self._ro_apply_btn.clicked.connect(self._on_apply_reorder)
    apply_row.addWidget(self._ro_apply_btn)
    layout.addLayout(apply_row)
    return widget


def _on_ro_browse(self) -> None:
    folder = QFileDialog.getExistingDirectory(self, "选择含 data.yaml 的数据集根目录")
    if folder:
        self._ro_dir = folder
        self._ro_dir_lbl.setText(Path(folder).name)


def _on_load_classes(self) -> None:
    dataset_dir = getattr(self, "_ro_dir", "")
    if not dataset_dir:
        _show_dataset_curation_toast("请先选择数据集根目录", "WARN")
        return

    yaml_path = Path(dataset_dir) / "data.yaml"
    if not yaml_path.exists():
        _show_dataset_curation_toast(
            f"未找到 data.yaml：{_dataset_curation_preview(yaml_path, 'toast_error_message_max_chars')}",
            "ERROR",
        )
        return

    names = self._parse_names_from_yaml(yaml_path)
    if not names:
        _show_dataset_curation_toast(
            "data.yaml 中未找到 names 字段，或格式不支持", "ERROR"
        )
        return

    self._ro_original_names = names[:]
    self._ro_list.clear()
    for idx, name in enumerate(names):
        item = QListWidgetItem(f"  [{idx:>2d}]  {name}")
        item.setData(Qt.ItemDataRole.UserRole, name)
        self._ro_list.addItem(item)

    self._append_plain_log(
        self._ro_log,
        f"✅ 已载入 {len(names)} 个类别，来自: {yaml_path}",
    )


def _parse_names_from_yaml(yaml_path: Path) -> list[str]:
    """Parse YOLO names field from data.yaml without PyYAML."""
    content = yaml_path.read_text(encoding="utf-8")
    lines = content.splitlines()
    names_d: dict[int, str] = {}
    in_names = False

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("names:"):
            rest = stripped[6:].strip()
            if rest.startswith("["):
                try:
                    values = ast.literal_eval(rest)
                    if isinstance(values, list):
                        return [str(value) for value in values]
                except (SyntaxError, ValueError) as exc:
                    logger.debug("Dataset class list is not a valid inline literal: %s", exc)
            in_names = True
            continue
        if in_names:
            if not (line.startswith(" ") or line.startswith("\t")):
                break
            if ":" in stripped:
                key, value = stripped.split(":", 1)
                try:
                    names_d[int(key.strip())] = value.strip()
                except ValueError:
                    pass

    if names_d:
        return [names_d[key] for key in sorted(names_d.keys())]
    return []


def _on_class_move_up(self) -> None:
    row = self._ro_list.currentRow()
    if row <= 0:
        return
    item = self._ro_list.takeItem(row)
    self._ro_list.insertItem(row - 1, item)
    self._ro_list.setCurrentRow(row - 1)
    self._update_list_indices()


def _on_class_move_down(self) -> None:
    row = self._ro_list.currentRow()
    if row < 0 or row >= self._ro_list.count() - 1:
        return
    item = self._ro_list.takeItem(row)
    self._ro_list.insertItem(row + 1, item)
    self._ro_list.setCurrentRow(row + 1)
    self._update_list_indices()


def _update_list_indices(self) -> None:
    for index in range(self._ro_list.count()):
        item = self._ro_list.item(index)
        name = item.data(Qt.ItemDataRole.UserRole)
        item.setText(f"  [{index:>2d}]  {name}")


def _on_apply_reorder(self) -> None:
    if self._thread and self._thread.isRunning():
        return

    dataset_dir = getattr(self, "_ro_dir", "")
    old_names = getattr(self, "_ro_original_names", [])
    if not dataset_dir or not old_names:
        _show_dataset_curation_toast("请先载入类别列表", "WARN")
        return
    if self._ro_list.count() == 0:
        return

    new_names = [
        self._ro_list.item(index).data(Qt.ItemDataRole.UserRole)
        for index in range(self._ro_list.count())
    ]
    if new_names == old_names:
        _show_dataset_curation_toast("顺序未变化，无需重排", "WARN")
        return

    self._ro_log.clear()
    self._append_plain_log(
        self._ro_log,
        f'旧顺序: {old_names[:6]}{"…" if len(old_names) > 6 else ""}',
    )
    self._append_plain_log(
        self._ro_log,
        f'新顺序: {new_names[:6]}{"…" if len(new_names) > 6 else ""}',
    )

    self._ro_apply_btn.setEnabled(False)
    self._ro_apply_btn.setText("⏳ 重映射中…")
    self._thread = _RemapThread(dataset_dir, old_names, new_names, parent=self)
    self._thread.log_msg.connect(
        lambda message: self._append_plain_log(self._ro_log, message)
    )
    self._thread.finished_ok.connect(self._on_remap_done)
    self._thread.error_occurred.connect(
        lambda message: _show_dataset_curation_toast(
            f"重映射失败: {_dataset_curation_preview(message, 'toast_error_message_max_chars')}",
            "ERROR",
        )
    )
    self._thread.finished.connect(
        lambda: (
            self._ro_apply_btn.setEnabled(True),
            self._ro_apply_btn.setText("✅ 应用重排"),
        )
    )
    self._thread.start()


def _on_remap_done(self, count: int) -> None:
    self._ro_original_names = [
        self._ro_list.item(index).data(Qt.ItemDataRole.UserRole)
        for index in range(self._ro_list.count())
    ]
    self._update_list_indices()
    _show_dataset_curation_toast(f"重排完成！已更新 {count} 个标注文件", "OK")


def _build_autolabel_tab(self) -> QWidget:
    """Build the auto-label tab."""
    settings = DatasetAutoLabelSettings.from_config()
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setSpacing(8)
    layout.setContentsMargins(10, 10, 10, 10)

    hint = QLabel(
        "使用已训练好的 YOLOv8 模型为未标注图片自动生成 YOLO 格式标注文件。"
    )
    hint.setWordWrap(True)
    hint.setObjectName("MutedText")
    layout.addWidget(hint)

    img_row = QHBoxLayout()
    img_row.addWidget(self._lbl("图片目录:"))
    self._al_img_lbl = QLabel("— 未选择 —")
    self._al_img_lbl.setObjectName("MutedText")
    self._al_img_lbl.setSizePolicy(
        QSizePolicy.Policy.Expanding,
        QSizePolicy.Policy.Preferred,
    )
    img_row.addWidget(self._al_img_lbl, 1)
    btn_img = QPushButton("浏览")
    btn_img.setObjectName("BtnSecondary")
    btn_img.setFixedWidth(56)
    btn_img.setCursor(Qt.CursorShape.PointingHandCursor)
    btn_img.clicked.connect(self._on_al_browse_img)
    img_row.addWidget(btn_img)
    layout.addLayout(img_row)

    mdl_row = QHBoxLayout()
    mdl_row.addWidget(self._lbl("模型文件:"))
    self._al_mdl_lbl = QLabel("— 未选择 —")
    self._al_mdl_lbl.setObjectName("MutedText")
    self._al_mdl_lbl.setSizePolicy(
        QSizePolicy.Policy.Expanding,
        QSizePolicy.Policy.Preferred,
    )
    mdl_row.addWidget(self._al_mdl_lbl, 1)
    btn_mdl = QPushButton("浏览")
    btn_mdl.setObjectName("BtnSecondary")
    btn_mdl.setFixedWidth(56)
    btn_mdl.setCursor(Qt.CursorShape.PointingHandCursor)
    btn_mdl.clicked.connect(self._on_al_browse_model)
    mdl_row.addWidget(btn_mdl)
    layout.addLayout(mdl_row)

    conf_row = QHBoxLayout()
    conf_row.addWidget(self._lbl("置信度:"))
    self._al_conf = QDoubleSpinBox()
    self._al_conf.setRange(0.05, 0.99)
    self._al_conf.setValue(get_gui_float_default("dataset_curation.autolabel_conf"))
    self._al_conf.setSingleStep(get_gui_float_default("dataset_curation.autolabel_conf_step"))
    self._al_conf.setDecimals(2)
    self._al_conf.setFixedWidth(70)
    conf_row.addWidget(self._al_conf)
    conf_row.addSpacing(12)
    conf_row.addWidget(
        QLabel(f"（标注将保存到图片目录同级 {settings.output_dirname}/）")
    )
    conf_row.addStretch()
    layout.addLayout(conf_row)

    self._al_progress = QProgressBar()
    self._al_progress.setRange(0, 100)
    self._al_progress.setValue(0)
    self._al_progress.setFixedHeight(10)
    self._al_progress.setObjectName("ProgressCyan")
    layout.addWidget(self._al_progress)

    self._al_log = QTextEdit()
    self._al_log.setReadOnly(True)
    self._al_log.setObjectName("CodeDisplay")
    self._al_log.setPlaceholderText("推理日志将在这里显示…")
    layout.addWidget(self._al_log, 1)

    btn_row = QHBoxLayout()
    btn_row.addStretch()
    self._al_cancel_btn = QPushButton("取消")
    self._al_cancel_btn.setObjectName("BtnSecondary")
    self._al_cancel_btn.setIcon(
        self._al_cancel_btn.style().standardIcon(QStyle.StandardPixmap.SP_MediaStop)
    )
    self._al_cancel_btn.setToolTip("取消自动标注")
    self._al_cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
    self._al_cancel_btn.setEnabled(False)
    self._al_cancel_btn.clicked.connect(self._on_al_cancel)
    btn_row.addWidget(self._al_cancel_btn)

    self._al_btn = QPushButton("开始自动标注")
    self._al_btn.setObjectName("BtnPrimary")
    self._al_btn.setIcon(
        self._al_btn.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay)
    )
    self._al_btn.setCursor(Qt.CursorShape.PointingHandCursor)
    self._al_btn.clicked.connect(self._on_al_start)
    btn_row.addWidget(self._al_btn)
    layout.addLayout(btn_row)
    return widget


def _on_al_browse_img(self) -> None:
    folder = QFileDialog.getExistingDirectory(self, "选择待标注图片目录")
    if folder:
        self._al_img_dir = folder
        self._al_img_lbl.setText(Path(folder).name)


def _on_al_browse_model(self) -> None:
    path, _ = QFileDialog.getOpenFileName(
        self,
        "选择 .pt 模型文件",
        "",
        "PyTorch 模型 (*.pt)",
    )
    if path:
        self._al_model_path = path
        self._al_mdl_lbl.setText(Path(path).name)


def _on_al_start(self) -> None:
    if self._thread and self._thread.isRunning():
        _show_dataset_curation_toast("已有数据集任务正在运行", "WARN")
        return

    img_dir = getattr(self, "_al_img_dir", "")
    model_path = getattr(self, "_al_model_path", "")
    if not img_dir or not model_path:
        _show_dataset_curation_toast("请先选择图片目录和模型文件", "WARN")
        return

    self._al_log.clear()
    self._al_progress.setValue(0)
    self._al_btn.setEnabled(False)
    self._al_btn.setText("推理中…")
    self._al_cancel_btn.setEnabled(True)
    self._thread = _AutoLabelThread(img_dir, model_path, self._al_conf.value(), parent=self)
    self._thread.log_msg.connect(
        lambda message: self._append_plain_log(self._al_log, message)
    )
    self._thread.progress.connect(self._al_progress.setValue)
    self._thread.cancelled.connect(
        lambda message: _show_dataset_curation_toast(message, "WARN")
    )
    self._thread.finished_ok.connect(
        lambda count: _show_dataset_curation_toast(
            f"自动标注完成！共处理 {count} 张图片", "OK"
        )
    )
    self._thread.error_occurred.connect(
        lambda message: _show_dataset_curation_toast(
            f"标注失败: {_dataset_curation_preview(message, 'toast_error_message_max_chars')}",
            "ERROR",
        )
    )
    self._thread.finished.connect(
        lambda: (
            self._al_btn.setEnabled(True),
            self._al_btn.setText("开始自动标注"),
            self._al_cancel_btn.setEnabled(False),
        )
    )
    self._thread.start()


def _on_al_cancel(self) -> None:
    if not self._thread or not self._thread.isRunning():
        return
    self._thread.requestInterruption()
    self._al_cancel_btn.setEnabled(False)
    _show_dataset_curation_toast("正在取消自动标注…", "INFO")


def _build_analysis_tab(self) -> QWidget:
    """Build the dataset analysis tab."""
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setSpacing(8)
    layout.setContentsMargins(10, 10, 10, 10)

    dir_row = QHBoxLayout()
    dir_row.addWidget(self._lbl("数据集目录:"))
    self._an_dir_lbl = QLabel("— 未选择 —")
    self._an_dir_lbl.setObjectName("MutedText")
    self._an_dir_lbl.setSizePolicy(
        QSizePolicy.Policy.Expanding,
        QSizePolicy.Policy.Preferred,
    )
    dir_row.addWidget(self._an_dir_lbl, 1)

    btn_dir = QPushButton("浏览")
    btn_dir.setObjectName("BtnSecondary")
    btn_dir.setFixedWidth(56)
    btn_dir.setCursor(Qt.CursorShape.PointingHandCursor)
    btn_dir.clicked.connect(self._on_an_browse)
    dir_row.addWidget(btn_dir)

    btn_ana = QPushButton("📊 分析")
    btn_ana.setObjectName("BtnPrimary")
    btn_ana.setCursor(Qt.CursorShape.PointingHandCursor)
    btn_ana.clicked.connect(self._on_an_start)
    dir_row.addWidget(btn_ana)
    layout.addLayout(dir_row)

    self._an_summary = QLabel("→ 选择数据集后点击“分析”")
    self._an_summary.setObjectName("MutedText")
    self._an_summary.setWordWrap(True)
    layout.addWidget(self._an_summary)

    charts_row = QHBoxLayout()
    charts_row.setSpacing(6)
    self._an_chart_lbls = []
    for title in ("类别分布", "BBox 中心热力图", "BBox 尺寸散点图"):
        frame = QWidget()
        frame_layout = QVBoxLayout(frame)
        frame_layout.setContentsMargins(4, 4, 4, 4)
        frame_layout.setSpacing(2)
        title_lbl = QLabel(title)
        title_lbl.setObjectName("MutedText")
        title_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        frame_layout.addWidget(title_lbl)
        img_lbl = QLabel("暂无数据")
        img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        img_lbl.setObjectName("MutedText")
        img_lbl.setMinimumSize(180, 150)
        frame_layout.addWidget(img_lbl, 1)
        self._an_chart_lbls.append(img_lbl)
        charts_row.addWidget(frame, 1)
    layout.addLayout(charts_row, 1)
    return widget


def _on_an_browse(self) -> None:
    folder = QFileDialog.getExistingDirectory(self, "选择含 data.yaml 的数据集根目录")
    if folder:
        self._an_dir = folder
        self._an_dir_lbl.setText(Path(folder).name)


def _on_an_start(self) -> None:
    if self._thread and self._thread.isRunning():
        return

    dataset_dir = getattr(self, "_an_dir", "")
    if not dataset_dir:
        _show_dataset_curation_toast("请先选择数据集根目录", "WARN")
        return

    self._an_summary.setText("⏳ 正在分析，请稍候…")
    for lbl in self._an_chart_lbls:
        lbl.setText("生成中…")
        lbl.setPixmap(QPixmap())

    self._thread = _AnalysisThread(dataset_dir, parent=self)
    self._thread.finished_ok.connect(self._on_an_done)
    self._thread.error_occurred.connect(
        lambda message: (
            self._an_summary.setText(f"❌ 分析失败: {message}"),
            _show_dataset_curation_toast(
                f"分析失败: {_dataset_curation_preview(message, 'toast_error_message_max_chars')}",
                "ERROR",
            ),
        )
    )
    self._thread.start()


def _on_an_done(self, result: dict) -> None:
    self._an_summary.setText(result.get("summary", ""))
    chart_paths = result.get("charts", [])
    for index, lbl in enumerate(self._an_chart_lbls):
        path = chart_paths[index] if index < len(chart_paths) else ""
        lbl.setPixmap(QPixmap())
        if path and Path(path).exists():
            pixmap = QPixmap(path)
            if not pixmap.isNull():
                pixmap = pixmap.scaled(
                    lbl.width() or 220,
                    lbl.height() or 160,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                lbl.setPixmap(pixmap)
                lbl.setText("")
                continue
        lbl.setText("无数据")

    _show_dataset_curation_toast("数据集分析完成", "OK")


def install_dataset_page_curation_tabs(dataset_page_cls) -> None:
    """Attach reorder, autolabel and analysis tabs to DatasetPage."""
    for fn in [
        _build_reorder_tab,
        _on_ro_browse,
        _on_load_classes,
        _parse_names_from_yaml,
        _on_class_move_up,
        _on_class_move_down,
        _update_list_indices,
        _on_apply_reorder,
        _on_remap_done,
        _build_autolabel_tab,
        _on_al_browse_img,
        _on_al_browse_model,
        _on_al_start,
        _on_al_cancel,
        _build_analysis_tab,
        _on_an_browse,
        _on_an_start,
        _on_an_done,
    ]:
        setattr(dataset_page_cls, fn.__name__, fn)


__all__ = ["install_dataset_page_curation_tabs"]
