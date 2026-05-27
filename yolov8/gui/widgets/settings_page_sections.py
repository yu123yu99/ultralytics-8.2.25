#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SettingsPage 的页面布局拆分。"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QDoubleSpinBox,
    QSizePolicy,
    QTableWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
    QHeaderView,
)

from yolov8.gui.widgets.settings_page_helpers import _btn_style, _make_group

_BG = "#0D1117"
_SURFACE = "#161B22"
_BORDER = "#30363D"
_CYAN = "#58A6FF"
_GREEN = "#3FB950"
_RED = "#F85149"
_YELLOW = "#D29922"
_TEXT = "#E6EDF3"
_MUTED = "#8B949E"


def _build_ui(self) -> None:
    root = QVBoxLayout(self)
    root.setContentsMargins(16, 16, 16, 16)
    root.setSpacing(6)

    header = QLabel("系统设置")
    header.setObjectName("PageTitle")
    root.addWidget(header)

    self._tabs = QTabWidget()
    self._tabs.setStyleSheet(
        f"""
        QTabWidget::pane {{
            background: {_SURFACE};
            border: 1px solid {_BORDER};
            border-radius: 8px;
        }}
        QTabBar::tab {{
            background: #1C2128;
            color: {_MUTED};
            padding: 7px 18px;
            font-size: 12px;
            border: 1px solid {_BORDER};
            border-radius: 6px 6px 0 0;
            margin-right: 2px;
        }}
        QTabBar::tab:selected {{
            background: {_SURFACE};
            color: {_CYAN};
            border-bottom: 2px solid {_CYAN};
        }}
    """
    )
    self._tabs.addTab(self._build_basic_tab(), "基础设置")
    self._tabs.addTab(self._build_backup_tab(), "备份管理")
    root.addWidget(self._tabs, 1)


def _build_basic_tab(self) -> QWidget:
    page = QWidget()
    root = QVBoxLayout(page)
    root.setContentsMargins(12, 12, 12, 12)
    root.setSpacing(0)

    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")

    body = QWidget()
    body.setStyleSheet("background: transparent;")
    body_layout = QVBoxLayout(body)
    body_layout.setSpacing(12)
    body_layout.setContentsMargins(0, 0, 8, 0)

    self._model_group = _make_group("模型")
    model_form = QFormLayout(self._model_group)
    model_form.setSpacing(8)
    self._model_path_edit = QLineEdit()
    self._device_combo = QComboBox()
    self._device_combo.addItem("自动", "auto")
    self._device_combo.addItem("CPU", "cpu")
    self._device_combo.addItem("CUDA:0", "cuda:0")
    self._device_combo.addItem("CUDA:1", "cuda:1")
    self._imgsz_spin = QSpinBox()
    self._imgsz_spin.setRange(32, 4096)
    self._imgsz_spin.setSingleStep(32)
    self._half_check = QCheckBox("启用 FP16 推理")
    model_form.addRow("模型路径:", self._model_path_edit)
    model_form.addRow("推理设备:", self._device_combo)
    model_form.addRow("输入尺寸:", self._imgsz_spin)
    model_form.addRow("", self._half_check)
    body_layout.addWidget(self._model_group)

    self._det_group = _make_group("检测")
    det_form = QFormLayout(self._det_group)
    det_form.setSpacing(8)
    self._conf_box = QDoubleSpinBox()
    self._conf_box.setRange(0.01, 0.99)
    self._conf_box.setDecimals(2)
    self._conf_box.setSingleStep(0.01)
    self._iou_box = QDoubleSpinBox()
    self._iou_box.setRange(0.01, 0.99)
    self._iou_box.setDecimals(2)
    self._iou_box.setSingleStep(0.01)
    self._maxdet_spin = QSpinBox()
    self._maxdet_spin.setRange(1, 10000)
    det_form.addRow("置信度:", self._conf_box)
    det_form.addRow("IOU:", self._iou_box)
    det_form.addRow("最大检测数:", self._maxdet_spin)
    body_layout.addWidget(self._det_group)

    self._train_group = _make_group("训练")
    train_form = QFormLayout(self._train_group)
    train_form.setSpacing(8)
    self._epochs_spin = QSpinBox()
    self._epochs_spin.setRange(1, 1000)
    self._batch_spin = QSpinBox()
    self._batch_spin.setRange(1, 512)
    self._train_imgsz_spin = QSpinBox()
    self._train_imgsz_spin.setRange(32, 4096)
    self._train_imgsz_spin.setSingleStep(32)
    self._lr_box = QDoubleSpinBox()
    self._lr_box.setDecimals(5)
    self._lr_box.setRange(1e-6, 1.0)
    self._optimizer_combo = QComboBox()
    self._optimizer_combo.addItems(["SGD", "Adam", "AdamW", "RMSProp"])
    self._train_cache_combo = QComboBox()
    self._train_cache_combo.addItem("关闭", "off")
    self._train_cache_combo.addItem("磁盘缓存", "disk")
    self._train_cache_combo.addItem("内存缓存", "ram")
    self._amp_check = QCheckBox("启用 AMP 混合精度训练")
    self._device_train = QComboBox()
    self._device_train.addItem("自动", "auto")
    self._device_train.addItem("CPU", "cpu")
    self._device_train.addItem("CUDA:0", "cuda:0")
    self._device_train.addItem("CUDA:1", "cuda:1")
    train_form.addRow("训练轮次:", self._epochs_spin)
    train_form.addRow("批大小:", self._batch_spin)
    train_form.addRow("训练图像尺寸:", self._train_imgsz_spin)
    train_form.addRow("学习率:", self._lr_box)
    train_form.addRow("优化器:", self._optimizer_combo)
    train_form.addRow("训练缓存:", self._train_cache_combo)
    train_form.addRow("训练设备:", self._device_train)
    train_form.addRow("", self._amp_check)
    body_layout.addWidget(self._train_group)

    self._legacy_group = _make_group("旧版 YOLO Runtime")
    legacy_form = QFormLayout(self._legacy_group)
    legacy_form.setSpacing(8)
    self._legacy_runtime_edits = {}
    self._legacy_runtime_status_labels = {}
    for family, title in (
        ("yolov5", "YOLOv5"),
        ("yolov6", "YOLOv6"),
        ("yolov7", "YOLOv7"),
        ("yolov9", "YOLOv9"),
    ):
        edit = QLineEdit()
        edit.setPlaceholderText(f"填写 {title} 源码目录，例如 {title.lower()}")
        btn = QPushButton("浏览")
        btn.setStyleSheet(_btn_style(_CYAN))
        btn.clicked.connect(lambda _checked=False, f=family: self._browse_legacy_runtime_dir(f))
        install_btn = QPushButton("安装")
        install_btn.setStyleSheet(_btn_style(_GREEN))
        install_btn.clicked.connect(lambda _checked=False, f=family: self._start_legacy_runtime_install(f))
        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(8)
        row_layout.addWidget(edit, 1)
        row_layout.addWidget(btn)
        row_layout.addWidget(install_btn)
        legacy_form.addRow(f"{title} 目录:", row)
        self._legacy_runtime_edits[family] = edit
        status_label = QLabel("未安装")
        status_label.setWordWrap(True)
        status_label.setStyleSheet(f"color: {_MUTED}; font-size: 11px;")
        legacy_form.addRow(f"{title} 状态:", status_label)
        self._legacy_runtime_status_labels[family] = status_label
    action_row = QHBoxLayout()
    self._legacy_install_all_btn = QPushButton("一键安装全部")
    self._legacy_install_all_btn.setStyleSheet(_btn_style(_GREEN))
    self._legacy_install_all_btn.clicked.connect(lambda: self._start_legacy_runtime_install(""))
    self._legacy_refresh_btn = QPushButton("刷新状态")
    self._legacy_refresh_btn.setStyleSheet(_btn_style(_CYAN))
    self._legacy_refresh_btn.clicked.connect(self._refresh_legacy_runtime_status)
    action_row.addWidget(self._legacy_install_all_btn)
    action_row.addWidget(self._legacy_refresh_btn)
    action_row.addStretch()
    legacy_form.addRow("", action_row)
    self._legacy_install_status = QLabel("点击“一键安装全部”可自动拉取官方 runtime 并写入设置。")
    self._legacy_install_status.setWordWrap(True)
    self._legacy_install_status.setStyleSheet(f"color: {_MUTED}; font-size: 11px;")
    legacy_form.addRow("", self._legacy_install_status)
    legacy_hint = QLabel("用于接入 YOLOv5 / v6 / v7 / v9 原版训练与验证脚本；未填写时仍可正常使用 YOLOv8/11 主链。")
    legacy_hint.setWordWrap(True)
    legacy_hint.setStyleSheet(f"color: {_MUTED}; font-size: 11px;")
    legacy_form.addRow("", legacy_hint)
    body_layout.addWidget(self._legacy_group)

    self._ecosystem_group = _make_group("外部 YOLO 生态 Runtime")
    ecosystem_form = QFormLayout(self._ecosystem_group)
    ecosystem_form.setSpacing(8)
    self._ecosystem_runtime_edits = {}
    self._ecosystem_runtime_status_labels = {}
    for family, title in (
        ("yolov3", "YOLOv3 / Darknet"),
        ("yolov4", "YOLOv4 / Darknet"),
        ("yolox", "YOLOX"),
        ("yolor", "YOLOR"),
        ("yolo_nas", "YOLO-NAS"),
        ("ppyoloe", "PP-YOLOE"),
    ):
        edit = QLineEdit()
        edit.setPlaceholderText(f"填写 {title} 官方源码或运行目录")
        btn = QPushButton("浏览")
        btn.setStyleSheet(_btn_style(_CYAN))
        btn.clicked.connect(lambda _checked=False, f=family: self._browse_ecosystem_runtime_dir(f))
        install_btn = QPushButton("安装")
        install_btn.setStyleSheet(_btn_style(_GREEN))
        install_btn.clicked.connect(lambda _checked=False, f=family: self._start_ecosystem_runtime_install(f))
        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(8)
        row_layout.addWidget(edit, 1)
        row_layout.addWidget(btn)
        row_layout.addWidget(install_btn)
        ecosystem_form.addRow(f"{title} 目录:", row)
        self._ecosystem_runtime_edits[family] = edit
        status_label = QLabel("未安装")
        status_label.setWordWrap(True)
        status_label.setStyleSheet(f"color: {_MUTED}; font-size: 11px;")
        ecosystem_form.addRow(f"{title} 状态:", status_label)
        self._ecosystem_runtime_status_labels[family] = status_label
    self._ppyoloe_export_python_edit = QLineEdit()
    self._ppyoloe_export_python_edit.setPlaceholderText("可选：为 PP-YOLOE ONNX 导出指定独立 Python 解释器")
    self._ppyoloe_export_python_btn = QPushButton("浏览")
    self._ppyoloe_export_python_btn.setStyleSheet(_btn_style(_CYAN))
    self._ppyoloe_export_python_btn.clicked.connect(self._browse_ppyoloe_export_python)
    ppyoloe_python_row = QWidget()
    ppyoloe_python_layout = QHBoxLayout(ppyoloe_python_row)
    ppyoloe_python_layout.setContentsMargins(0, 0, 0, 0)
    ppyoloe_python_layout.setSpacing(8)
    ppyoloe_python_layout.addWidget(self._ppyoloe_export_python_edit, 1)
    ppyoloe_python_layout.addWidget(self._ppyoloe_export_python_btn)
    ecosystem_form.addRow("PP-YOLOE 导出 Python:", ppyoloe_python_row)
    ecosystem_action_row = QHBoxLayout()
    self._ecosystem_install_all_btn = QPushButton("一键安装全部")
    self._ecosystem_install_all_btn.setStyleSheet(_btn_style(_GREEN))
    self._ecosystem_install_all_btn.clicked.connect(lambda: self._start_ecosystem_runtime_install(""))
    self._ecosystem_refresh_btn = QPushButton("刷新状态")
    self._ecosystem_refresh_btn.setStyleSheet(_btn_style(_CYAN))
    self._ecosystem_refresh_btn.clicked.connect(self._refresh_ecosystem_runtime_status)
    ecosystem_action_row.addWidget(self._ecosystem_install_all_btn)
    ecosystem_action_row.addWidget(self._ecosystem_refresh_btn)
    ecosystem_action_row.addStretch()
    ecosystem_form.addRow("", ecosystem_action_row)
    self._ecosystem_install_status = QLabel("用于登记更广的 YOLO 生态 runtime；当前阶段先完成家族识别、设置与前置灰置。")
    self._ecosystem_install_status.setWordWrap(True)
    self._ecosystem_install_status.setStyleSheet(f"color: {_MUTED}; font-size: 11px;")
    ecosystem_form.addRow("", self._ecosystem_install_status)
    ecosystem_hint = QLabel("覆盖 YOLOv3 / YOLOv4 / YOLOX / YOLOR / YOLO-NAS / PP-YOLOE 等生态；后续桥接完成后将逐步接入训练与验证执行链。")
    ecosystem_hint.setWordWrap(True)
    ecosystem_hint.setStyleSheet(f"color: {_MUTED}; font-size: 11px;")
    ecosystem_form.addRow("", ecosystem_hint)
    body_layout.addWidget(self._ecosystem_group)

    self._support_group = _make_group("YOLO 支持矩阵")
    support_layout = QVBoxLayout(self._support_group)
    support_layout.setSpacing(8)
    support_action_row = QHBoxLayout()
    self._support_refresh_btn = QPushButton("刷新支持矩阵")
    self._support_refresh_btn.setStyleSheet(_btn_style(_CYAN))
    self._support_refresh_btn.clicked.connect(self._refresh_yolo_support_matrix)
    support_action_row.addWidget(self._support_refresh_btn)
    support_action_row.addStretch()
    support_layout.addLayout(support_action_row)
    self._yolo_support_summary = QLabel("正在统计当前家族与能力开放状态...")
    self._yolo_support_summary.setWordWrap(True)
    self._yolo_support_summary.setStyleSheet(f"color: {_MUTED}; font-size: 11px;")
    support_layout.addWidget(self._yolo_support_summary)
    self._yolo_support_table = QTableWidget(0, 12)
    self._yolo_support_table.setHorizontalHeaderLabels(
        ["家族", "任务", "训练", "验证", "推理", "跟踪", "导出", "报告", "排行", "A/B", "发布", "说明"]
    )
    self._yolo_support_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
    self._yolo_support_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
    for idx in range(2, 11):
        self._yolo_support_table.horizontalHeader().setSectionResizeMode(idx, QHeaderView.ResizeMode.ResizeToContents)
    self._yolo_support_table.horizontalHeader().setSectionResizeMode(11, QHeaderView.ResizeMode.Stretch)
    self._yolo_support_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    self._yolo_support_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    self._yolo_support_table.setAlternatingRowColors(True)
    self._yolo_support_table.setStyleSheet(
        f"""
        QTableWidget {{
            background: {_SURFACE}; color: {_TEXT};
            gridline-color: {_BORDER}; font-size: 11px;
            border: 1px solid {_BORDER};
        }}
        QHeaderView::section {{
            background: #1C2128; color: {_CYAN};
            font-size: 11px; font-weight: 600;
            padding: 6px; border: 1px solid {_BORDER};
        }}
        """
    )
    support_layout.addWidget(self._yolo_support_table, 1)
    body_layout.addWidget(self._support_group)

    self._log_group = _make_group("日志与界面")
    log_form = QFormLayout(self._log_group)
    log_form.setSpacing(8)
    self._log_level_combo = QComboBox()
    self._log_level_combo.addItems(["DEBUG", "INFO", "WARNING", "ERROR"])
    self._log_file_edit = QLineEdit()
    self._console_check = QCheckBox("同时输出到控制台")
    self._theme_combo = QComboBox()
    self._theme_combo.addItem("暗黑模式", "dark")
    self._theme_combo.addItem("明亮模式", "light")
    log_form.addRow("日志级别:", self._log_level_combo)
    log_form.addRow("日志文件:", self._log_file_edit)
    log_form.addRow("界面主题:", self._theme_combo)
    log_form.addRow("", self._console_check)
    body_layout.addWidget(self._log_group)

    body_layout.addStretch()
    scroll.setWidget(body)
    root.addWidget(scroll, 1)

    sep = QFrame()
    sep.setFrameShape(QFrame.Shape.HLine)
    root.addWidget(sep)

    btn_row = QHBoxLayout()
    btn_row.setContentsMargins(0, 10, 0, 0)
    btn_row.addStretch()

    btn_reset = QPushButton("重新加载")
    btn_reset.setObjectName("BtnSecondary")
    btn_reset.setCursor(Qt.CursorShape.PointingHandCursor)
    btn_reset.clicked.connect(self._load_values)

    btn_save = QPushButton("保存设置")
    btn_save.setObjectName("BtnPrimary")
    btn_save.setCursor(Qt.CursorShape.PointingHandCursor)
    btn_save.clicked.connect(self._save_values)

    btn_row.addWidget(btn_reset)
    btn_row.addWidget(btn_save)
    root.addLayout(btn_row)
    return page


def _build_backup_tab(self) -> QWidget:
    page = QWidget()
    root = QVBoxLayout(page)
    root.setContentsMargins(12, 12, 12, 12)
    root.setSpacing(10)

    cfg_box = _make_group("备份策略")
    policy_form = QFormLayout(cfg_box)
    policy_form.setSpacing(8)

    self._bak_dir = QLineEdit()
    self._bak_dir.setPlaceholderText("data/backups")

    self._bak_time = QLineEdit()
    self._bak_time.setPlaceholderText("02:00")
    self._bak_time.setMaximumWidth(160)

    self._bak_max = QSpinBox()
    self._bak_max.setRange(1, 365)
    self._bak_max.setValue(7)
    self._bak_max.setSuffix(" 份")
    self._bak_max.setToolTip("旧备份会自动清理。")

    policy_form.addRow("备份目录:", self._bak_dir)
    policy_form.addRow("每日备份时间:", self._bak_time)
    policy_form.addRow("保留数量:", self._bak_max)

    self._bak_save_btn = QPushButton("保存备份策略")
    self._bak_save_btn.setStyleSheet(_btn_style(_CYAN))
    self._bak_save_btn.clicked.connect(self._on_backup_save_cfg)
    policy_form.addRow("", self._bak_save_btn)
    root.addWidget(cfg_box)

    action_row = QHBoxLayout()
    self._bak_now_btn = QPushButton("立即备份")
    self._bak_now_btn.setStyleSheet(_btn_style(_GREEN))
    self._bak_now_btn.clicked.connect(self._on_backup_now)
    action_row.addWidget(self._bak_now_btn)

    self._bak_restore_btn = QPushButton("恢复所选备份")
    self._bak_restore_btn.setStyleSheet(_btn_style(_YELLOW))
    self._bak_restore_btn.clicked.connect(self._on_restore)
    action_row.addWidget(self._bak_restore_btn)

    self._bak_refresh_btn = QPushButton("刷新列表")
    self._bak_refresh_btn.setStyleSheet(_btn_style(_CYAN))
    self._bak_refresh_btn.clicked.connect(self._refresh_backup_list)
    action_row.addWidget(self._bak_refresh_btn)
    action_row.addStretch()
    root.addLayout(action_row)

    self._bak_status = QLabel("就绪")
    self._bak_status.setStyleSheet(f"color: {_MUTED}; font-size: 11px;")
    root.addWidget(self._bak_status)

    self._bak_table = QTableWidget(0, 3)
    self._bak_table.setHorizontalHeaderLabels(
        ["文件名", "大小 (MB)", "创建时间"]
    )
    self._bak_table.horizontalHeader().setSectionResizeMode(
        0, QHeaderView.ResizeMode.Stretch
    )
    self._bak_table.horizontalHeader().setSectionResizeMode(
        1, QHeaderView.ResizeMode.ResizeToContents
    )
    self._bak_table.horizontalHeader().setSectionResizeMode(
        2, QHeaderView.ResizeMode.ResizeToContents
    )
    self._bak_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    self._bak_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    self._bak_table.setStyleSheet(
        f"""
        QTableWidget {{
            background: {_SURFACE}; color: {_TEXT};
            gridline-color: {_BORDER}; font-size: 12px;
            border: 1px solid {_BORDER};
        }}
        QHeaderView::section {{
            background: #1C2128; color: {_CYAN};
            font-size: 11px; font-weight: 600;
            padding: 6px; border: 1px solid {_BORDER};
        }}
    """
    )
    root.addWidget(self._bak_table, 1)

    note = QLabel("恢复备份后请重启应用，以完整应用恢复后的设置。")
    note.setStyleSheet(f"color: {_YELLOW}; font-size: 10px;")
    root.addWidget(note)

    self._load_backup_cfg()
    self._refresh_backup_list()
    return page


def install_settings_page_sections(page_cls) -> None:
    page_cls._build_ui = _build_ui
    page_cls._build_basic_tab = _build_basic_tab
    page_cls._build_backup_tab = _build_backup_tab


__all__ = [
    "_build_backup_tab",
    "_build_basic_tab",
    "_build_ui",
    "install_settings_page_sections",
]
