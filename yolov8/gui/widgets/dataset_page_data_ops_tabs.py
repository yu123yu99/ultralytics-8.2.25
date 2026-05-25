#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tab builders extracted from DatasetPage for data-ops style tools."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from yolov8.gui.widgets.dataset_page_workers import (
    _BlendThread,
    _ClusterThread,
    _PoissonThread,
)
from yolov8.gui.widgets.toast_notification import ToastNotification


def _small_label(text: str) -> QLabel:
    label = QLabel(text)
    label.setStyleSheet("color:#9CA3AF; font-size:11px;")
    label.setFixedWidth(72)
    return label


def _build_cluster_tab(self) -> QWidget:
    """Build the cluster analysis tab."""
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setSpacing(6)
    layout.setContentsMargins(10, 10, 10, 10)

    hint = QLabel(
        "使用预训练 ResNet-18 提取图像语义特征，经 PCA 降到二维散点图后，"
        "快速观察数据集的多样性与聚类情况。"
    )
    hint.setWordWrap(True)
    hint.setStyleSheet("color:#6B7280;font-size:10px;padding-bottom:4px;")
    layout.addWidget(hint)

    top = QHBoxLayout()
    top.addWidget(_small_label("图片目录:"))
    self._cl_dir_lbl = QLabel("— 未选择 —")
    self._cl_dir_lbl.setStyleSheet("color:#6B7280;font-size:11px;")
    self._cl_dir_lbl.setSizePolicy(
        QSizePolicy.Policy.Expanding,
        QSizePolicy.Policy.Preferred,
    )
    top.addWidget(self._cl_dir_lbl, 1)

    btn_dir = QPushButton("浏览")
    btn_dir.setObjectName("BtnSecondary")
    btn_dir.setFixedWidth(56)
    btn_dir.setCursor(Qt.CursorShape.PointingHandCursor)
    btn_dir.clicked.connect(self._on_cl_browse)
    top.addWidget(btn_dir)

    top.addWidget(_small_label("最多:"))
    self._cl_max = QSpinBox()
    self._cl_max.setRange(50, 5000)
    self._cl_max.setValue(500)
    self._cl_max.setSingleStep(50)
    self._cl_max.setFixedWidth(65)
    self._cl_max.setToolTip("最多参与聚类分析的图片数量。")
    top.addWidget(self._cl_max)

    self._cl_btn = QPushButton("🧩 分析")
    self._cl_btn.setObjectName("BtnPrimary")
    self._cl_btn.setCursor(Qt.CursorShape.PointingHandCursor)
    self._cl_btn.clicked.connect(self._on_cl_start)
    top.addWidget(self._cl_btn)
    layout.addLayout(top)

    self._cl_prog = QProgressBar()
    self._cl_prog.setRange(0, 100)
    self._cl_prog.setValue(0)
    self._cl_prog.setFixedHeight(8)
    self._cl_prog.setStyleSheet(
        "QProgressBar{background:#1F2937;border-radius:4px;border:none;}"
        "QProgressBar::chunk{background:#A78BFA;border-radius:4px;}"
    )
    layout.addWidget(self._cl_prog)

    self._cl_img_lbl = QLabel("→ 选择图片目录并点击“分析”")
    self._cl_img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
    self._cl_img_lbl.setStyleSheet(
        "color:#374151;font-size:11px;background:#0D1117;border-radius:6px;"
    )
    self._cl_img_lbl.setMinimumHeight(260)
    layout.addWidget(self._cl_img_lbl, 1)

    self._cl_status = QLabel("")
    self._cl_status.setStyleSheet("color:#6B7280;font-size:9px;")
    layout.addWidget(self._cl_status)
    return widget


def _on_cl_browse(self) -> None:
    folder = QFileDialog.getExistingDirectory(self, "选择图片目录")
    if folder:
        self._cl_dir = folder
        self._cl_dir_lbl.setText(Path(folder).name)


def _on_cl_start(self) -> None:
    cl_dir = getattr(self, "_cl_dir", "")
    if not cl_dir:
        ToastNotification.show_message("请先选择图片目录", level="WARN")
        return

    self._cl_img_lbl.setText("⏳ 正在提取特征，请稍候…")
    self._cl_img_lbl.setPixmap(QPixmap())
    self._cl_prog.setValue(0)
    self._cl_btn.setEnabled(False)
    self._cl_btn.setText("⏳ 分析中…")

    self._thread = _ClusterThread(cl_dir, self._cl_max.value(), parent=self)
    self._thread.progress.connect(self._cl_prog.setValue)
    self._thread.status_msg.connect(self._cl_status.setText)
    self._thread.finished_ok.connect(self._on_cl_done)
    self._thread.error_occurred.connect(
        lambda message: (
            self._cl_img_lbl.setText(f"❌ {message}"),
            ToastNotification.show_message(
                f"聚类失败: {message[:60]}",
                level="ERROR",
            ),
        )
    )
    self._thread.finished.connect(
        lambda: (
            self._cl_btn.setEnabled(True),
            self._cl_btn.setText("🧩 分析"),
        )
    )
    self._thread.start()


def _on_cl_done(self, chart_path: str) -> None:
    pixmap = QPixmap(chart_path)
    if pixmap.isNull():
        self._cl_img_lbl.setText("生成图表失败")
        return

    pixmap = pixmap.scaled(
        self._cl_img_lbl.width() or 500,
        self._cl_img_lbl.height() or 280,
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )
    self._cl_img_lbl.setPixmap(pixmap)
    self._cl_img_lbl.setText("")
    ToastNotification.show_message("特征聚类分析完成", level="OK")


def _build_poisson_tab(self) -> QWidget:
    """Build the Poisson blending tab."""
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setSpacing(6)
    layout.setContentsMargins(10, 10, 10, 10)

    hint = QLabel(
        "泊松融合会优化目标边缘与背景之间的梯度过渡，"
        "让合成结果看起来更自然。"
    )
    hint.setWordWrap(True)
    hint.setStyleSheet("color:#6B7280;font-size:10px;padding-bottom:4px;")
    layout.addWidget(hint)

    for dir_attr, label_attr, title, slot_name in [
        ("_po_src_dir", "_po_src_lbl", "数据集目录:", "_on_po_browse_src"),
        ("_po_bg_dir", "_po_bg_lbl", "背景图目录:", "_on_po_browse_bg"),
    ]:
        row = QHBoxLayout()
        row.addWidget(_small_label(title))
        label = QLabel("— 未选择 —")
        label.setStyleSheet("color:#6B7280;font-size:11px;")
        label.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Preferred,
        )
        setattr(self, label_attr, label)
        row.addWidget(label, 1)

        button = QPushButton("浏览")
        button.setObjectName("BtnSecondary")
        button.setFixedWidth(56)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.clicked.connect(getattr(self, slot_name))
        row.addWidget(button)
        layout.addLayout(row)
        setattr(self, dir_attr, "")

    opt_row = QHBoxLayout()
    opt_row.addWidget(_small_label("模式:"))
    self._po_mode = QComboBox()
    self._po_mode.addItems(
        [
            "NORMAL（标准混合）",
            "MIXED（混合梯度，保留更多纹理）",
        ]
    )
    self._po_mode.setFixedWidth(200)
    opt_row.addWidget(self._po_mode)
    opt_row.addSpacing(12)
    opt_row.addWidget(_small_label("随机旋转背景:"))
    self._po_aug = QCheckBox()
    self._po_aug.setChecked(True)
    opt_row.addWidget(self._po_aug)
    opt_row.addStretch()
    layout.addLayout(opt_row)

    self._po_prog = QProgressBar()
    self._po_prog.setRange(0, 100)
    self._po_prog.setValue(0)
    self._po_prog.setFixedHeight(8)
    self._po_prog.setStyleSheet(
        "QProgressBar{background:#1F2937;border-radius:4px;border:none;}"
        "QProgressBar::chunk{background:#34D399;border-radius:4px;}"
    )
    layout.addWidget(self._po_prog)

    self._po_log = QTextEdit()
    self._po_log.setReadOnly(True)
    self._po_log.setStyleSheet(
        "background:#0A0E1A;color:#D1D5DB;font-size:10px;border:none;"
    )
    self._po_log.setPlaceholderText("融合日志将在这里显示…")
    layout.addWidget(self._po_log, 1)

    btn_row = QHBoxLayout()
    btn_row.addStretch()
    self._po_btn = QPushButton("🎨 开始泊松融合")
    self._po_btn.setObjectName("BtnPrimary")
    self._po_btn.setCursor(Qt.CursorShape.PointingHandCursor)
    self._po_btn.clicked.connect(self._on_po_start)
    btn_row.addWidget(self._po_btn)
    layout.addLayout(btn_row)
    return widget


def _on_po_browse_src(self) -> None:
    folder = QFileDialog.getExistingDirectory(self, "选择合成数据集目录")
    if folder:
        self._po_src_dir = folder
        self._po_src_lbl.setText(Path(folder).name)


def _on_po_browse_bg(self) -> None:
    folder = QFileDialog.getExistingDirectory(self, "选择背景图片目录")
    if folder:
        self._po_bg_dir = folder
        self._po_bg_lbl.setText(Path(folder).name)


def _on_po_start(self) -> None:
    src = getattr(self, "_po_src_dir", "")
    bg = getattr(self, "_po_bg_dir", "")
    if not src or not bg:
        ToastNotification.show_message("请选择数据集目录和背景图目录", level="WARN")
        return

    self._po_log.clear()
    self._po_prog.setValue(0)
    self._po_btn.setEnabled(False)
    self._po_btn.setText("⏳ 融合中…")

    self._thread = _PoissonThread(
        src,
        bg,
        self._po_mode.currentIndex(),
        self._po_aug.isChecked(),
        parent=self,
    )
    self._thread.log_msg.connect(self._po_log.append)
    self._thread.progress.connect(self._po_prog.setValue)
    self._thread.finished_ok.connect(
        lambda out_dir: ToastNotification.show_message(
            f"泊松融合完成: {Path(out_dir).name}",
            level="OK",
        )
    )
    self._thread.error_occurred.connect(
        lambda message: ToastNotification.show_message(
            f"泊松融合失败: {message[:60]}",
            level="ERROR",
        )
    )
    self._thread.finished.connect(
        lambda: (
            self._po_btn.setEnabled(True),
            self._po_btn.setText("🎨 开始泊松融合"),
        )
    )
    self._thread.start()


def _build_blend_tab(self) -> QWidget:
    """Build the dataset blend tab."""
    widget = QWidget()
    root = QVBoxLayout(widget)
    root.setContentsMargins(12, 12, 12, 12)
    root.setSpacing(10)

    desc = QLabel(
        "将两个数据集按指定比例采样合并，并自动生成可直接训练的 "
        "merged_data.yaml。"
    )
    desc.setWordWrap(True)
    desc.setStyleSheet("color:#6B7280; font-size:10px;")
    root.addWidget(desc)

    sel_box = QGroupBox("数据集目录")
    sel_box.setStyleSheet(
        "QGroupBox{color:#9CA3AF;font-size:11px;"
        "border:1px solid #1F2937;border-radius:6px;margin-top:6px;padding:8px;}"
        "QGroupBox::title{subcontrol-origin:margin;left:8px;}"
    )
    form = QFormLayout(sel_box)
    form.setSpacing(8)

    def _dir_row(label_text: str, name_attr: str, path_attr: str) -> None:
        row = QHBoxLayout()
        label = QLabel("— 未选择 —")
        label.setStyleSheet("color:#6B7280;font-size:11px;")
        label.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Preferred,
        )
        row.addWidget(label, 1)

        button = QPushButton("浏览")
        button.setObjectName("BtnSecondary")
        button.setFixedWidth(52)

        def _pick(_label: QLabel = label, _path_attr: str = path_attr) -> None:
            directory = QFileDialog.getExistingDirectory(widget, f"选择{label_text}")
            if directory:
                setattr(widget, _path_attr, directory)
                _label.setText(Path(directory).name)
                _label.setToolTip(directory)

        button.clicked.connect(_pick)
        row.addWidget(button)

        setattr(widget, path_attr, "")
        setattr(widget, "_lbl_" + name_attr, label)
        form.addRow(type(self)._lbl(label_text + ":"), row)

    _dir_row("数据集 A (主数据集)", "a", "_blend_path_a")
    _dir_row("数据集 B (辅数据集)", "b", "_blend_path_b")
    _dir_row("输出目录", "out", "_blend_path_out")

    name_row = QHBoxLayout()
    widget._blend_name_a_edit = QLineEdit("Dataset A")
    widget._blend_name_a_edit.setFixedWidth(120)
    widget._blend_name_a_edit.setStyleSheet(
        "background:#0A0E1A;color:#D1D5DB;border:1px solid #1F2937;"
        "border-radius:4px;padding:2px 4px;font-size:11px;"
    )
    widget._blend_name_b_edit = QLineEdit("Dataset B")
    widget._blend_name_b_edit.setFixedWidth(120)
    widget._blend_name_b_edit.setStyleSheet(
        "background:#0A0E1A;color:#D1D5DB;border:1px solid #1F2937;"
        "border-radius:4px;padding:2px 4px;font-size:11px;"
    )
    name_row.addWidget(QLabel("A 名称:"))
    name_row.addWidget(widget._blend_name_a_edit)
    name_row.addSpacing(16)
    name_row.addWidget(QLabel("B 名称:"))
    name_row.addWidget(widget._blend_name_b_edit)
    name_row.addStretch()
    form.addRow(type(self)._lbl("数据集标签:"), name_row)
    root.addWidget(sel_box)

    ratio_box = QGroupBox("混合比例")
    ratio_box.setStyleSheet(
        "QGroupBox{color:#9CA3AF;font-size:11px;"
        "border:1px solid #1F2937;border-radius:6px;margin-top:6px;padding:8px;}"
        "QGroupBox::title{subcontrol-origin:margin;left:8px;}"
    )
    ratio_layout = QVBoxLayout(ratio_box)

    ratio_hint = QLabel()
    ratio_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
    ratio_hint.setStyleSheet("color:#00E5FF;font-size:14px;font-weight:bold;")

    slider = QSlider(Qt.Orientation.Horizontal)
    slider.setRange(10, 90)
    slider.setValue(80)
    slider.setStyleSheet(
        "QSlider::groove:horizontal{height:6px;background:#1F2937;border-radius:3px;}"
        "QSlider::handle:horizontal{width:16px;height:16px;margin:-5px 0;"
        "background:#00E5FF;border-radius:8px;}"
        "QSlider::sub-page:horizontal{background:#00E5FF;border-radius:3px;}"
    )

    def _update_ratio(value: int) -> None:
        ratio_hint.setText(
            f"A（{widget._blend_name_a_edit.text()}）{value}%  :  "
            f"B（{widget._blend_name_b_edit.text()}）{100 - value}%"
        )
        widget._blend_ratio_a = value / 100.0
        widget._blend_ratio_b = (100 - value) / 100.0

    slider.valueChanged.connect(_update_ratio)
    widget._blend_name_a_edit.textChanged.connect(lambda _: _update_ratio(slider.value()))
    widget._blend_name_b_edit.textChanged.connect(lambda _: _update_ratio(slider.value()))
    _update_ratio(80)

    ratio_layout.addWidget(ratio_hint)
    ratio_layout.addWidget(slider)
    ratio_layout.addWidget(type(self)._lbl("  拖动滑块调整 A 的采样比例（B = 100% - A）"))
    root.addWidget(ratio_box)

    widget._blend_progress = QProgressBar()
    widget._blend_progress.setRange(0, 100)
    widget._blend_progress.setValue(0)
    widget._blend_progress.setFixedHeight(8)
    widget._blend_progress.setStyleSheet(
        "QProgressBar{background:#1F2937;border-radius:4px;border:none;}"
        "QProgressBar::chunk{background:#6366F1;border-radius:4px;}"
    )
    root.addWidget(widget._blend_progress)

    widget._blend_log = QTextEdit()
    widget._blend_log.setReadOnly(True)
    widget._blend_log.setFixedHeight(160)
    widget._blend_log.setStyleSheet(
        "background:#0A0E1A;color:#D1D5DB;font-size:10px;border:none;"
    )
    root.addWidget(widget._blend_log)

    btn_row = QHBoxLayout()
    widget._blend_btn = QPushButton("🔀 开始混合并生成 merged_data.yaml")
    widget._blend_btn.setObjectName("BtnPrimary")
    widget._blend_btn.setCursor(Qt.CursorShape.PointingHandCursor)

    def _on_blend() -> None:
        if getattr(widget, "_blend_thread", None) and widget._blend_thread.isRunning():
            ToastNotification.show_message("混合任务正在执行，请稍候", level="WARN")
            return

        path_a = getattr(widget, "_blend_path_a", "")
        path_b = getattr(widget, "_blend_path_b", "")
        path_out = getattr(widget, "_blend_path_out", "")
        if not path_a or not path_b:
            ToastNotification.show_message("请先选择两个数据集目录", level="WARN")
            return
        if not path_out:
            path_out = str(Path(path_a).parent / "merged_dataset")
            widget._blend_log.append(f"输出目录自动设置为: {path_out}")

        widget._blend_log.clear()
        widget._blend_progress.setRange(0, 0)
        widget._blend_btn.setEnabled(False)

        thread = _BlendThread(
            dataset_a_dir=path_a,
            dataset_b_dir=path_b,
            ratio_a=getattr(widget, "_blend_ratio_a", 0.8),
            ratio_b=getattr(widget, "_blend_ratio_b", 0.2),
            output_dir=path_out,
            dataset_a_name=widget._blend_name_a_edit.text() or "数据集A",
            dataset_b_name=widget._blend_name_b_edit.text() or "数据集B",
        )
        thread.log_msg.connect(widget._blend_log.append)
        thread.progress.connect(
            lambda current, total: (
                widget._blend_progress.setRange(0, total),
                widget._blend_progress.setValue(current),
            )
        )
        thread.finished_ok.connect(
            lambda yaml_path: (
                ToastNotification.show_message(
                    f"混合完成，data.yaml -> {Path(yaml_path).name}",
                    level="OK",
                ),
                widget._blend_btn.setEnabled(True),
            )
        )
        thread.error_occurred.connect(
            lambda error: (
                widget._blend_log.append(f"❌ {error}"),
                ToastNotification.show_message(
                    f"混合失败: {error[:40]}",
                    level="ERROR",
                ),
                widget._blend_btn.setEnabled(True),
                widget._blend_progress.setRange(0, 100),
            )
        )
        thread.finished.connect(lambda: widget._blend_progress.setRange(0, 100))
        widget._blend_thread = thread
        thread.start()

    widget._blend_btn.clicked.connect(_on_blend)
    btn_row.addWidget(widget._blend_btn)
    btn_row.addStretch()
    root.addLayout(btn_row)
    root.addStretch()
    return widget


def install_dataset_page_data_ops_tabs(dataset_page_cls) -> None:
    """Attach extracted data-ops tab builders to DatasetPage."""
    for fn in [
        _build_cluster_tab,
        _on_cl_browse,
        _on_cl_start,
        _on_cl_done,
        _build_poisson_tab,
        _on_po_browse_src,
        _on_po_browse_bg,
        _on_po_start,
        _build_blend_tab,
    ]:
        setattr(dataset_page_cls, fn.__name__, fn)


__all__ = ["install_dataset_page_data_ops_tabs"]
