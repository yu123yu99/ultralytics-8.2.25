#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DatasetPage augmentation tab UI assembly."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QStyle,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from yolov8.data.dataset_augmentation_config import DatasetAugmentationSettings
from yolov8.gui.widgets.gui_defaults import get_gui_bool_default, get_gui_int_default


def _augment_task_type_items() -> list[tuple[str, str]]:
    supported = set(DatasetAugmentationSettings.from_config().supported_task_types)
    items = [
        ("目标检测", "detect"),
        ("图像分类", "classify"),
        ("实例分割", "segment"),
        ("姿态估计", "pose"),
        ("旋转框检测", "obb"),
        ("通用任务", "generic"),
    ]
    return [item for item in items if item[1] in supported]


def _build_augment_tab(self) -> QWidget:
    settings = DatasetAugmentationSettings.from_config()
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setSpacing(8)
    layout.setContentsMargins(10, 10, 10, 10)

    preset_row = QGridLayout()
    preset_row.setHorizontalSpacing(8)
    preset_row.addWidget(self._lbl("任务类型:"), 0, 0)
    self._a_task_type_combo = QComboBox()
    for label, value in _augment_task_type_items():
        self._a_task_type_combo.addItem(label, value)
    preset_row.addWidget(self._a_task_type_combo, 0, 1)

    preset_row.addWidget(self._lbl("预设名称:"), 0, 2)
    self._a_preset_name_edit = QLineEdit()
    self._a_preset_name_edit.setPlaceholderText("例如：夜间巡检增强方案")
    preset_row.addWidget(self._a_preset_name_edit, 0, 3)

    preset_row.addWidget(self._lbl("已有预设:"), 1, 0)
    self._a_preset_combo = QComboBox()
    self._a_preset_combo.addItem("请选择预设", "")
    preset_row.addWidget(self._a_preset_combo, 1, 1)

    save_btn = QPushButton("保存预设")
    save_btn.setObjectName("BtnSecondary")
    save_btn.clicked.connect(self._save_augmentation_preset)
    preset_row.addWidget(save_btn, 1, 2)

    apply_btn = QPushButton("套用预设")
    apply_btn.setObjectName("BtnSecondary")
    apply_btn.clicked.connect(self._apply_augmentation_preset)
    preset_row.addWidget(apply_btn, 1, 3)

    compare_btn = QPushButton("对比预设")
    compare_btn.setObjectName("BtnSecondary")
    compare_btn.clicked.connect(self._compare_augmentation_preset)
    preset_row.addWidget(compare_btn, 1, 4)

    self._a_preset_status = QLabel("增强预设中心已就绪。")
    self._a_preset_status.setObjectName("MutedText")
    preset_row.addWidget(self._a_preset_status, 2, 0, 1, 5)
    layout.addLayout(preset_row)

    sep0 = QFrame()
    sep0.setFrameShape(QFrame.Shape.HLine)
    sep0.setObjectName("HorizontalSeparator")
    layout.addWidget(sep0)

    row_i = QHBoxLayout()
    row_i.addWidget(self._lbl("图像目录:"))
    self._a_img_lbl = QLabel("未选择")
    self._a_img_lbl.setObjectName("MutedText")
    self._a_img_lbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
    row_i.addWidget(self._a_img_lbl, 1)
    btn_img = QPushButton("浏览")
    btn_img.setObjectName("BtnSecondary")
    btn_img.setFixedWidth(64)
    btn_img.setIcon(btn_img.style().standardIcon(QStyle.StandardPixmap.SP_DirOpenIcon))
    btn_img.clicked.connect(
        lambda: self._pick_images_dir(
            self._a_img_lbl,
            "_a_img_path",
            self._a_lbl_lbl,
            "_a_lbl_path",
        )
    )
    row_i.addWidget(btn_img)
    layout.addLayout(row_i)

    row_lbl = QHBoxLayout()
    row_lbl.addWidget(self._lbl("标签目录:"))
    self._a_lbl_lbl = QLabel("未选择")
    self._a_lbl_lbl.setObjectName("MutedText")
    self._a_lbl_lbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
    row_lbl.addWidget(self._a_lbl_lbl, 1)
    btn_lbl = QPushButton("浏览")
    btn_lbl.setObjectName("BtnSecondary")
    btn_lbl.setFixedWidth(64)
    btn_lbl.setIcon(btn_lbl.style().standardIcon(QStyle.StandardPixmap.SP_DirOpenIcon))
    btn_lbl.clicked.connect(lambda: self._pick_dir(self._a_lbl_lbl, "_a_lbl_path"))
    row_lbl.addWidget(btn_lbl)
    layout.addLayout(row_lbl)

    row_out = QHBoxLayout()
    row_out.addWidget(self._lbl("输出目录:"))
    self._a_out_lbl = QLabel(f"默认输出到图像目录同级 {settings.output_dirname}/")
    self._a_out_lbl.setObjectName("MutedText")
    self._a_out_lbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
    row_out.addWidget(self._a_out_lbl, 1)
    btn_out = QPushButton("浏览")
    btn_out.setObjectName("BtnSecondary")
    btn_out.setFixedWidth(64)
    btn_out.setIcon(btn_out.style().standardIcon(QStyle.StandardPixmap.SP_DirOpenIcon))
    btn_out.clicked.connect(lambda: self._pick_dir(self._a_out_lbl, "_a_out_path"))
    row_out.addWidget(btn_out)
    layout.addLayout(row_out)

    sep1 = QFrame()
    sep1.setFrameShape(QFrame.Shape.HLine)
    sep1.setObjectName("HorizontalSeparator")
    layout.addWidget(sep1)

    group_lbl = QLabel("选择增强策略（可多选）")
    group_lbl.setObjectName("FormSectionLabel")
    layout.addWidget(group_lbl)

    def _cb_row(text: str, tip: str, default: bool = True) -> QCheckBox:
        cb = QCheckBox(text)
        cb.setChecked(default)
        cb.setToolTip(tip)
        cb.setObjectName("TabCheckBox")
        return cb

    grid = QGridLayout()
    grid.setSpacing(4)
    grid.setContentsMargins(6, 0, 6, 0)

    self._aug_flip_h = _cb_row("水平翻转", "随机左右镜像", get_gui_bool_default("dataset_augmentation.flip_h_enabled"))
    self._aug_flip_v = _cb_row("垂直翻转", "随机上下镜像", get_gui_bool_default("dataset_augmentation.flip_v_enabled"))
    self._aug_rotate = _cb_row(
        "随机旋转",
        f"在 ±{settings.rotate_max_degrees:g}° 范围内旋转图像和标注",
        get_gui_bool_default("dataset_augmentation.rotate_enabled"),
    )
    self._aug_bright = _cb_row("亮度/对比度", "随机调整亮度和对比度", get_gui_bool_default("dataset_augmentation.bright_enabled"))
    self._aug_hsv = _cb_row("HSV 色偏", "随机调整色调、饱和度和明度", get_gui_bool_default("dataset_augmentation.hsv_enabled"))
    self._aug_noise = _cb_row("高斯噪声", "为图像加入轻微高斯噪声", get_gui_bool_default("dataset_augmentation.noise_enabled"))
    self._aug_blur = _cb_row("随机模糊", "高斯模糊、运动模糊或中值滤波", get_gui_bool_default("dataset_augmentation.blur_enabled"))
    self._aug_scale = _cb_row("随机缩放", "对目标区域做轻微缩放", get_gui_bool_default("dataset_augmentation.scale_enabled"))
    self._aug_cutout = _cb_row("CutOut 遮挡", "随机遮挡局部区域", get_gui_bool_default("dataset_augmentation.cutout_enabled"))
    self._aug_mosaic = _cb_row("Mosaic 拼接", "随机 4 图拼接并合并标注", get_gui_bool_default("dataset_augmentation.mosaic_enabled"))

    items = [
        self._aug_flip_h,
        self._aug_flip_v,
        self._aug_rotate,
        self._aug_bright,
        self._aug_hsv,
        self._aug_noise,
        self._aug_blur,
        self._aug_scale,
        self._aug_cutout,
        self._aug_mosaic,
    ]
    for idx, cb in enumerate(items):
        grid.addWidget(cb, idx // 2, idx % 2)
    layout.addLayout(grid)

    sep2 = QFrame()
    sep2.setFrameShape(QFrame.Shape.HLine)
    sep2.setObjectName("HorizontalSeparator")
    layout.addWidget(sep2)

    row_n = QHBoxLayout()
    row_n.addWidget(self._lbl("每图增强次数:"))
    self._a_num = QSpinBox()
    self._a_num.setRange(1, settings.max_augmentations_per_image)
    self._a_num.setValue(get_gui_int_default("dataset_augmentation.copies_per_image"))
    self._a_num.setFixedWidth(60)
    self._a_num.setToolTip("每张原图生成多少张增强图")
    row_n.addWidget(self._a_num)
    row_n.addSpacing(16)

    self._a_copy_orig = QCheckBox("保留原始图像")
    self._a_copy_orig.setChecked(get_gui_bool_default("dataset_augmentation.copy_original"))
    self._a_copy_orig.setObjectName("TabCheckBox")
    row_n.addWidget(self._a_copy_orig)
    self._a_overwrite = QCheckBox("覆盖现有输出")
    self._a_overwrite.setChecked(settings.overwrite)
    self._a_overwrite.setObjectName("TabCheckBox")
    row_n.addWidget(self._a_overwrite)
    row_n.addStretch()

    self._a_cancel_btn = QPushButton("取消")
    self._a_cancel_btn.setObjectName("BtnSecondary")
    self._a_cancel_btn.setIcon(
        self._a_cancel_btn.style().standardIcon(QStyle.StandardPixmap.SP_MediaStop)
    )
    self._a_cancel_btn.setToolTip("取消数据增强")
    self._a_cancel_btn.setEnabled(False)
    self._a_cancel_btn.clicked.connect(self._on_augment_cancel)
    row_n.addWidget(self._a_cancel_btn)

    self._a_btn = QPushButton("开始增强")
    self._a_btn.setObjectName("BtnPrimary")
    self._a_btn.setFixedWidth(110)
    self._a_btn.setIcon(
        self._a_btn.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay)
    )
    self._a_btn.clicked.connect(self._on_augment_run)
    row_n.addWidget(self._a_btn)
    layout.addLayout(row_n)

    self._a_prog = QProgressBar()
    self._a_prog.setRange(0, 100)
    self._a_prog.setValue(0)
    self._a_prog.setFixedHeight(8)
    self._a_prog.setObjectName("PurpleProgress")
    layout.addWidget(self._a_prog)

    self._a_log = QTextEdit()
    self._a_log.setReadOnly(True)
    self._a_log.setObjectName("CodeDisplay")
    layout.addWidget(self._a_log, 1)

    self._a_task_type_combo.currentIndexChanged.connect(lambda: self._refresh_augmentation_presets())
    self._refresh_augmentation_presets()
    return widget
