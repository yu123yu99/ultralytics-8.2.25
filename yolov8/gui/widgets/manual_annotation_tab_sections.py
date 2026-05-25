#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ManualAnnotationTab 的页面布局拆分。"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)


def init_ui(self):
    main_layout = QHBoxLayout(self)
    main_layout.setContentsMargins(10, 10, 10, 10)
    main_layout.setSpacing(10)

    splitter = QSplitter(Qt.Orientation.Horizontal)

    left_panel = QWidget()
    left_layout = QVBoxLayout(left_panel)
    left_layout.setContentsMargins(0, 0, 0, 0)

    btn_open_dir = QPushButton("打开图片目录")
    btn_open_dir.setObjectName("BtnSecondary")
    btn_open_dir.clicked.connect(self.on_open_dir)
    left_layout.addWidget(btn_open_dir)

    self.lbl_dir_info = QLabel("未选择目录")
    self.lbl_dir_info.setStyleSheet("color:#9CA3AF; font-size:11px;")
    self.lbl_dir_info.setWordWrap(True)
    left_layout.addWidget(self.lbl_dir_info)

    btn_load_classes = QPushButton("加载 classes.txt")
    btn_load_classes.setObjectName("BtnSecondary")
    btn_load_classes.clicked.connect(self.on_load_classes)
    left_layout.addWidget(btn_load_classes)

    self.combo_classes = QComboBox()
    self.combo_classes.addItems(self.classes)
    self.combo_classes.currentIndexChanged.connect(self.on_class_changed)
    class_label = QLabel("当前绘制类别:")
    class_label.setStyleSheet("color:#D1D5DB; font-size:11px;")
    left_layout.addWidget(class_label)
    left_layout.addWidget(self.combo_classes)

    image_list_label = QLabel("图片列表:")
    image_list_label.setStyleSheet("color:#D1D5DB; font-size:11px; margin-top:10px;")
    left_layout.addWidget(image_list_label)
    self.list_images = QListWidget()
    self.list_images.setStyleSheet(
        "background:#0D1117; color:#E5E7EB; border:1px solid #1F2937;"
    )
    self.list_images.currentRowChanged.connect(self.on_image_selected)
    left_layout.addWidget(self.list_images, 1)

    left_panel.setMinimumWidth(220)
    left_panel.setMaximumWidth(320)
    splitter.addWidget(left_panel)

    right_panel = QWidget()
    right_layout = QVBoxLayout(right_panel)
    right_layout.setContentsMargins(0, 0, 0, 0)

    top_bar = QHBoxLayout()
    self.lbl_current_img = QLabel("未加载图片")
    self.lbl_current_img.setStyleSheet(
        "color:#00E5FF; font-weight:bold; font-size:12px;"
    )
    top_bar.addWidget(self.lbl_current_img, 1)

    btn_prev = QPushButton("上一张 (A)")
    btn_prev.setObjectName("BtnSecondary")
    btn_prev.setShortcut("A")
    btn_prev.clicked.connect(self.on_prev_image)
    top_bar.addWidget(btn_prev)

    btn_next = QPushButton("下一张 (D)")
    btn_next.setObjectName("BtnSecondary")
    btn_next.setShortcut("D")
    btn_next.clicked.connect(self.on_next_image)
    top_bar.addWidget(btn_next)

    btn_save = QPushButton("保存标注 (S)")
    btn_save.setObjectName("BtnPrimary")
    btn_save.setShortcut("S")
    btn_save.clicked.connect(self.on_save_label)
    top_bar.addWidget(btn_save)

    btn_smart = QPushButton("智能标注 (P)")
    btn_smart.setObjectName("BtnSecondary")
    btn_smart.setShortcut("P")
    btn_smart.clicked.connect(self.on_smart_annotate)
    top_bar.addWidget(btn_smart)

    btn_version = QPushButton("版本管理")
    btn_version.setObjectName("BtnSecondary")
    btn_version.clicked.connect(self.on_version_control)
    top_bar.addWidget(btn_version)

    right_layout.addLayout(top_bar)

    self.scroll_area = QScrollArea()
    self.scroll_area.setWidgetResizable(True)
    self.scroll_area.setStyleSheet("background:#0A0E1A; border:1px solid #1F2937;")
    self.canvas = self.AnnotationCanvas()
    self.scroll_area.setWidget(self.canvas)
    right_layout.addWidget(self.scroll_area, 1)

    hint = QLabel(
        "鼠标左键拖动创建框，右键点击框可删除。"
        "快捷键：A 上一张，D 下一张，S 保存，P 智能标注。"
        "切换图片时会自动保存当前标注。"
    )
    hint.setStyleSheet("color:#6B7280; font-size:11px;")
    hint.setWordWrap(True)
    right_layout.addWidget(hint)

    splitter.addWidget(right_panel)
    splitter.setStretchFactor(0, 0)
    splitter.setStretchFactor(1, 1)

    main_layout.addWidget(splitter)


def install_manual_annotation_tab_sections(page_cls) -> None:
    page_cls.init_ui = init_ui


__all__ = ["init_ui", "install_manual_annotation_tab_sections"]
