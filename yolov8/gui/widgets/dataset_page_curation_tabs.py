#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Curation-oriented tabs extracted from DatasetPage."""

from __future__ import annotations

import ast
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
    QTextEdit,
    QVBoxLayout,
    QWidget,
    QFileDialog,
)

from yolov8.gui.widgets.dataset_page_workers import (
    _AnalysisThread,
    _AutoLabelThread,
    _RemapThread,
)
from yolov8.gui.widgets.gui_defaults import get_gui_float_default
from yolov8.gui.widgets.toast_notification import ToastNotification


def _build_reorder_tab(self) -> QWidget:
    """Build the class reorder tab."""
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setSpacing(8)
    layout.setContentsMargins(10, 10, 10, 10)

    dir_row = QHBoxLayout()
    dir_row.addWidget(self._lbl("数据集目录:"))
    self._ro_dir_lbl = QLabel("— 未选择 —")
    self._ro_dir_lbl.setStyleSheet("color:#6B7280; font-size:11px;")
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
    hint.setStyleSheet("color:#6B7280; font-size:10px; padding:2px 0;")
    layout.addWidget(hint)

    list_row = QHBoxLayout()
    self._ro_list = QListWidget()
    self._ro_list.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
    self._ro_list.setDefaultDropAction(Qt.DropAction.MoveAction)
    self._ro_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    self._ro_list.model().rowsMoved.connect(lambda *_: self._update_list_indices())
    self._ro_list.setStyleSheet(
        "QListWidget{background:#0D1117;color:#E5E7EB;font-size:12px;border:1px solid #1F2937;border-radius:6px;}"
        "QListWidget::item{padding:6px 10px;border-bottom:1px solid #1F2937;}"
        "QListWidget::item:selected{background:#1E3A4A;color:#00E5FF;}"
        "QListWidget::item:hover{background:#161D2B;}"
    )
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
    self._ro_log.setStyleSheet(
        "background:#0A0E1A; color:#D1D5DB; font-size:10px; border:none;"
    )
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
        ToastNotification.show_message("请先选择数据集根目录", level="WARN")
        return

    yaml_path = Path(dataset_dir) / "data.yaml"
    if not yaml_path.exists():
        ToastNotification.show_message(f"未找到 data.yaml：{yaml_path}", level="ERROR")
        return

    names = self._parse_names_from_yaml(yaml_path)
    if not names:
        ToastNotification.show_message("data.yaml 中未找到 names 字段，或格式不支持", level="ERROR")
        return

    self._ro_original_names = names[:]
    self._ro_list.clear()
    for idx, name in enumerate(names):
        item = QListWidgetItem(f"  [{idx:>2d}]  {name}")
        item.setData(Qt.ItemDataRole.UserRole, name)
        self._ro_list.addItem(item)

    self._ro_log.append(
        f'<span style="color:#00E5FF; font-size:10px;">✅ 已载入 {len(names)} 个类别，来自: {yaml_path}</span>'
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
                except Exception:
                    pass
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
        ToastNotification.show_message("请先载入类别列表", level="WARN")
        return
    if self._ro_list.count() == 0:
        return

    new_names = [
        self._ro_list.item(index).data(Qt.ItemDataRole.UserRole)
        for index in range(self._ro_list.count())
    ]
    if new_names == old_names:
        ToastNotification.show_message("顺序未变化，无需重排", level="WARN")
        return

    self._ro_log.clear()
    self._ro_log.append(
        f'<span style="color:#9CA3AF; font-size:10px;">旧顺序: {old_names[:6]}{"…" if len(old_names) > 6 else ""}</span>'
    )
    self._ro_log.append(
        f'<span style="color:#00E5FF; font-size:10px;">新顺序: {new_names[:6]}{"…" if len(new_names) > 6 else ""}</span>'
    )

    self._ro_apply_btn.setEnabled(False)
    self._ro_apply_btn.setText("⏳ 重映射中…")
    self._thread = _RemapThread(dataset_dir, old_names, new_names, parent=self)
    self._thread.log_msg.connect(
        lambda message: self._ro_log.append(
            f'<span style="color:#D1D5DB; font-size:10px;">{message}</span>'
        )
    )
    self._thread.finished_ok.connect(self._on_remap_done)
    self._thread.error_occurred.connect(
        lambda message: ToastNotification.show_message(f"重映射失败: {message[:50]}", level="ERROR")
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
    ToastNotification.show_message(f"重排完成！已更新 {count} 个标注文件", level="OK")


def _build_autolabel_tab(self) -> QWidget:
    """Build the auto-label tab."""
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setSpacing(8)
    layout.setContentsMargins(10, 10, 10, 10)

    hint = QLabel(
        "使用已训练好的 YOLOv8 模型为未标注图片自动生成 YOLO 格式标注文件。"
    )
    hint.setWordWrap(True)
    hint.setStyleSheet("color:#6B7280; font-size:10px; padding-bottom:4px;")
    layout.addWidget(hint)

    img_row = QHBoxLayout()
    img_row.addWidget(self._lbl("图片目录:"))
    self._al_img_lbl = QLabel("— 未选择 —")
    self._al_img_lbl.setStyleSheet("color:#6B7280; font-size:11px;")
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
    self._al_mdl_lbl.setStyleSheet("color:#6B7280; font-size:11px;")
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
    conf_row.addWidget(QLabel("（标注将保存到图片目录同级 auto_labels/）"))
    conf_row.addStretch()
    layout.addLayout(conf_row)

    self._al_progress = QProgressBar()
    self._al_progress.setRange(0, 100)
    self._al_progress.setValue(0)
    self._al_progress.setFixedHeight(10)
    self._al_progress.setStyleSheet(
        "QProgressBar{background:#1F2937; border-radius:5px; border:none;}"
        "QProgressBar::chunk{background:#00E5FF; border-radius:5px;}"
    )
    layout.addWidget(self._al_progress)

    self._al_log = QTextEdit()
    self._al_log.setReadOnly(True)
    self._al_log.setStyleSheet(
        "background:#0A0E1A; color:#D1D5DB; font-size:10px; border:none;"
    )
    self._al_log.setPlaceholderText("推理日志将在这里显示…")
    layout.addWidget(self._al_log, 1)

    btn_row = QHBoxLayout()
    btn_row.addStretch()
    self._al_btn = QPushButton("🤖 开始自动标注")
    self._al_btn.setObjectName("BtnPrimary")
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
        return

    img_dir = getattr(self, "_al_img_dir", "")
    model_path = getattr(self, "_al_model_path", "")
    if not img_dir or not model_path:
        ToastNotification.show_message("请先选择图片目录和模型文件", level="WARN")
        return

    self._al_log.clear()
    self._al_progress.setValue(0)
    self._al_btn.setEnabled(False)
    self._al_btn.setText("⏳ 推理中…")
    self._thread = _AutoLabelThread(img_dir, model_path, self._al_conf.value(), parent=self)
    self._thread.log_msg.connect(
        lambda message: self._al_log.append(
            f'<span style="color:#D1D5DB; font-size:10px;">{message}</span>'
        )
    )
    self._thread.progress.connect(self._al_progress.setValue)
    self._thread.finished_ok.connect(
        lambda count: ToastNotification.show_message(f"自动标注完成！共处理 {count} 张图片", level="OK")
    )
    self._thread.error_occurred.connect(
        lambda message: ToastNotification.show_message(f"标注失败: {message[:50]}", level="ERROR")
    )
    self._thread.finished.connect(
        lambda: (
            self._al_btn.setEnabled(True),
            self._al_btn.setText("🤖 开始自动标注"),
        )
    )
    self._thread.start()


def _build_analysis_tab(self) -> QWidget:
    """Build the dataset analysis tab."""
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setSpacing(8)
    layout.setContentsMargins(10, 10, 10, 10)

    dir_row = QHBoxLayout()
    dir_row.addWidget(self._lbl("数据集目录:"))
    self._an_dir_lbl = QLabel("— 未选择 —")
    self._an_dir_lbl.setStyleSheet("color:#6B7280; font-size:11px;")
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
    self._an_summary.setStyleSheet(
        "color:#9CA3AF; font-size:10px; padding:4px; background:#111827; border-radius:4px;"
    )
    self._an_summary.setWordWrap(True)
    layout.addWidget(self._an_summary)

    charts_row = QHBoxLayout()
    charts_row.setSpacing(6)
    self._an_chart_lbls = []
    for title in ("类别分布", "BBox 中心热力图", "BBox 尺寸散点图"):
        frame = QWidget()
        frame.setStyleSheet("background:#111827; border-radius:6px;")
        frame_layout = QVBoxLayout(frame)
        frame_layout.setContentsMargins(4, 4, 4, 4)
        frame_layout.setSpacing(2)
        title_lbl = QLabel(title)
        title_lbl.setStyleSheet("color:#6B7280; font-size:9px;")
        title_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        frame_layout.addWidget(title_lbl)
        img_lbl = QLabel("暂无数据")
        img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        img_lbl.setStyleSheet("color:#374151; font-size:10px;")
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
        ToastNotification.show_message("请先选择数据集根目录", level="WARN")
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
            ToastNotification.show_message(f"分析失败: {message[:50]}", level="ERROR"),
        )
    )
    self._thread.start()


def _on_an_done(self, result: dict) -> None:
    self._an_summary.setText(result.get("summary", ""))
    chart_paths = result.get("charts", [])
    for lbl, path in zip(self._an_chart_lbls, chart_paths):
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
        else:
            lbl.setText("无数据")

    ToastNotification.show_message("数据集分析完成", level="OK")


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
        _build_analysis_tab,
        _on_an_browse,
        _on_an_start,
        _on_an_done,
    ]:
        setattr(dataset_page_cls, fn.__name__, fn)


__all__ = ["install_dataset_page_curation_tabs"]
