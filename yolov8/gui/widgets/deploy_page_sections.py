#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DeployPage 的页面布局。"""
from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from yolov8.gui.widgets.gui_defaults import (
    get_gui_default,
    get_gui_bool_default,
    get_gui_int_default,
)
from yolov8.gui.widgets.control_metrics import apply_action_button_metrics


_BROWSE_BUTTON_WIDTH = 78
_PRIMARY_BUTTON_WIDTH = 140
_FIELD_PACKAGE_BUTTON_WIDTH = 154
_OPEN_PACKAGE_BUTTON_WIDTH = 128
_MIDAS_BUTTON_MIN_WIDTH = 170
_RESTORE_BUTTON_MIN_WIDTH = 96
_RESTORE_WIDE_BUTTON_MIN_WIDTH = 128


def _build_ui(self) -> None:
    root = QVBoxLayout(self)
    root.setContentsMargins(14, 14, 14, 14)
    root.setSpacing(10)

    title = QLabel("边缘部署与 TensorRT 调优")
    title.setObjectName("PageTitle")
    root.addWidget(title)

    tabs = QTabWidget()
    tabs.setObjectName("PageTab")
    tabs.addTab(self._build_deploy_tab(), "部署打包")
    tabs.addTab(self._build_trt_tab(), "TensorRT 调优")
    tabs.addTab(self._build_upgrade_tab(), "升级助手")
    root.addWidget(tabs, 1)

    bottom = QHBoxLayout()
    bottom.addStretch()
    btn_ensemble = QPushButton("混合集成沙盒")
    btn_ensemble.setObjectName("BtnEnsemble")
    btn_ensemble.clicked.connect(self._open_ensemble_sandbox)
    bottom.addWidget(btn_ensemble)
    root.addLayout(bottom)


def _build_deploy_tab(self) -> QWidget:
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setSpacing(10)

    cfg_card = QFrame()
    cfg_card.setObjectName("Card")
    form = QFormLayout(cfg_card)
    form.setSpacing(8)

    model_layout = QHBoxLayout()
    self._model_lbl = QLabel("将使用默认配置中的模型")
    self._model_lbl.setObjectName("MutedText")
    self._model_lbl.setSizePolicy(
        QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
    )
    model_layout.addWidget(self._model_lbl, 1)
    btn_model = QPushButton("浏览")
    btn_model.setObjectName("BtnSecondary")
    apply_action_button_metrics(btn_model, fixed_width=_BROWSE_BUTTON_WIDTH)
    btn_model.clicked.connect(self._choose_model)
    model_layout.addWidget(btn_model)
    form.addRow(self._mklbl("模型权重:"), model_layout)

    self._platform_combo = QComboBox()
    self._platform_combo.addItem("通用边缘设备", "edge")
    self._platform_combo.addItem("Jetson", "jetson")
    self._platform_combo.addItem("树莓派", "raspberry_pi")
    self._platform_combo.addItem("x86 服务器", "x86_server")
    self._platform_combo.addItem("移动 NPU", "mobile_npu")
    platform_index = self._platform_combo.findData(
        str(get_gui_default("deploy.platform"))
    )
    if platform_index >= 0:
        self._platform_combo.setCurrentIndex(platform_index)
    form.addRow(self._mklbl("目标平台:"), self._platform_combo)

    options = QHBoxLayout()
    self._onnx_chk = QCheckBox("ONNX")
    self._onnx_chk.setChecked(get_gui_bool_default("deploy.export_onnx_enabled"))
    self._trt_chk = QCheckBox("TensorRT")
    self._fp16_chk = QCheckBox("FP16")
    self._bench_chk = QCheckBox("性能基准测试")
    self._smooth_chk = QCheckBox("时序平滑")
    self._smooth_chk.setToolTip("减少流式推理中的闪烁和抖动。")
    for checkbox in (
        self._onnx_chk,
        self._trt_chk,
        self._fp16_chk,
        self._bench_chk,
        self._smooth_chk,
    ):
        checkbox.setObjectName("TabCheckBox")
        options.addWidget(checkbox)
    options.addStretch()
    form.addRow(self._mklbl("导出选项:"), options)
    layout.addWidget(cfg_card)

    self._deploy_progress = QProgressBar()
    self._deploy_progress.setRange(0, 0)
    self._deploy_progress.setVisible(False)
    self._deploy_progress.setFixedHeight(6)
    self._deploy_progress.setObjectName("DeployProgress")
    layout.addWidget(self._deploy_progress)

    self._deploy_status_lbl = QLabel("Ready")
    self._deploy_status_lbl.setObjectName("MutedText")
    self._deploy_status_lbl.setWordWrap(True)
    layout.addWidget(self._deploy_status_lbl)

    button_row = QHBoxLayout()
    button_row.setSpacing(8)
    self._btn_deploy = QPushButton("开始部署")
    self._btn_deploy.setObjectName("BtnPrimary")
    apply_action_button_metrics(self._btn_deploy, fixed_width=_PRIMARY_BUTTON_WIDTH)
    self._btn_deploy.clicked.connect(self._on_deploy)
    button_row.addWidget(self._btn_deploy)

    self._btn_midas = QPushButton("导出 MiDaS 深度模型")
    self._btn_midas.setObjectName("BtnMidasExport")
    apply_action_button_metrics(self._btn_midas, min_width=_MIDAS_BUTTON_MIN_WIDTH)
    self._btn_midas.clicked.connect(self._on_export_midas)
    button_row.addWidget(self._btn_midas)

    self._btn_field_package = QPushButton("生成现场交付包")
    self._btn_field_package.setObjectName("BtnSecondary")
    apply_action_button_metrics(
        self._btn_field_package,
        fixed_width=_FIELD_PACKAGE_BUTTON_WIDTH,
    )
    self._btn_field_package.clicked.connect(self._on_field_package)
    button_row.addWidget(self._btn_field_package)

    self._btn_open_deploy_package = QPushButton("打开部署包")
    self._btn_open_deploy_package.setObjectName("BtnSecondary")
    apply_action_button_metrics(
        self._btn_open_deploy_package,
        fixed_width=_OPEN_PACKAGE_BUTTON_WIDTH,
    )
    self._btn_open_deploy_package.setEnabled(False)
    self._btn_open_deploy_package.clicked.connect(self._on_open_deploy_package)
    button_row.addWidget(self._btn_open_deploy_package)

    button_row.addStretch()
    layout.addLayout(button_row)

    self._deploy_verification_list = QListWidget()
    self._deploy_verification_list.setObjectName("VerificationChecklist")
    self._deploy_verification_list.setFixedHeight(118)
    self._deploy_verification_list.setVisible(False)
    layout.addWidget(self._deploy_verification_list)

    self._deploy_log = QTextEdit()
    self._deploy_log.setReadOnly(True)
    self._deploy_log.setObjectName("CodeDisplay")
    layout.addWidget(self._deploy_log, 1)

    self._deploy_result_lbl = QLabel("")
    self._deploy_result_lbl.setObjectName("StatusSuccessLabel")
    self._deploy_result_lbl.setWordWrap(True)
    layout.addWidget(self._deploy_result_lbl)
    return widget


def _build_trt_tab(self) -> QWidget:
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setSpacing(10)

    trt_card = QFrame()
    trt_card.setObjectName("Card")
    form = QFormLayout(trt_card)
    form.setSpacing(8)

    test_layout = QHBoxLayout()
    self._test_img_lbl = QLabel("未选择测试图片")
    self._test_img_lbl.setObjectName("MutedText")
    self._test_img_lbl.setSizePolicy(
        QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
    )
    test_layout.addWidget(self._test_img_lbl, 1)
    btn_test = QPushButton("浏览")
    btn_test.setObjectName("BtnSecondary")
    apply_action_button_metrics(btn_test, fixed_width=_BROWSE_BUTTON_WIDTH)
    btn_test.clicked.connect(self._choose_test_image)
    test_layout.addWidget(btn_test)
    form.addRow(self._mklbl("测试图片:"), test_layout)

    precision_layout = QHBoxLayout()
    self._fp32_chk = QCheckBox("FP32")
    self._fp16_chk2 = QCheckBox("FP16")
    self._fp16_chk2.setChecked(get_gui_bool_default("deploy.trt_fp16_enabled"))
    for checkbox in (self._fp32_chk, self._fp16_chk2):
        checkbox.setObjectName("TabCheckBox")
        precision_layout.addWidget(checkbox)
    precision_layout.addStretch()
    form.addRow(self._mklbl("精度选项:"), precision_layout)

    self._runs_spin = QSpinBox()
    self._runs_spin.setRange(10, 1000)
    self._runs_spin.setValue(get_gui_int_default("deploy.benchmark_runs"))
    self._runs_spin.setFixedWidth(80)
    form.addRow(self._mklbl("每档测试次数:"), self._runs_spin)
    layout.addWidget(trt_card)

    self._btn_trt = QPushButton("开始 TRT 调优")
    self._btn_trt.setObjectName("BtnPrimary")
    apply_action_button_metrics(self._btn_trt, fixed_width=_PRIMARY_BUTTON_WIDTH)
    self._btn_trt.clicked.connect(self._on_trt_tune)
    layout.addWidget(self._btn_trt)

    self._trt_log = QTextEdit()
    self._trt_log.setReadOnly(True)
    self._trt_log.setObjectName("CodeDisplay")
    layout.addWidget(self._trt_log, 1)

    self._trt_result_lbl = QLabel("")
    self._trt_result_lbl.setObjectName("StatusSuccessLabel")
    self._trt_result_lbl.setWordWrap(True)
    layout.addWidget(self._trt_result_lbl)
    return widget


def _build_upgrade_tab(self) -> QWidget:
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setSpacing(10)

    upgrade_card = QFrame()
    upgrade_card.setObjectName("Card")
    form = QFormLayout(upgrade_card)
    form.setSpacing(8)

    pkg_row = QHBoxLayout()
    self._upgrade_pkg_lbl = QLabel("将自动使用最新现场交付包")
    self._upgrade_pkg_lbl.setObjectName("MutedText")
    self._upgrade_pkg_lbl.setSizePolicy(
        QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
    )
    pkg_row.addWidget(self._upgrade_pkg_lbl, 1)
    btn_pkg = QPushButton("浏览")
    btn_pkg.setObjectName("BtnSecondary")
    apply_action_button_metrics(btn_pkg, fixed_width=_BROWSE_BUTTON_WIDTH)
    btn_pkg.clicked.connect(self._choose_upgrade_package)
    pkg_row.addWidget(btn_pkg)
    form.addRow(self._mklbl("交付包/目录:"), pkg_row)

    self._upgrade_result_lbl = QLabel("尚未执行现场部署升级自检")
    self._upgrade_result_lbl.setWordWrap(True)
    self._upgrade_result_lbl.setObjectName("MutedText")
    form.addRow(self._mklbl("当前状态:"), self._upgrade_result_lbl)
    layout.addWidget(upgrade_card)

    self._btn_upgrade = QPushButton("执行升级助手")
    self._btn_upgrade.setObjectName("BtnPrimary")
    apply_action_button_metrics(self._btn_upgrade, fixed_width=_PRIMARY_BUTTON_WIDTH)
    self._btn_upgrade.clicked.connect(self._on_run_upgrade_assistant)
    layout.addWidget(self._btn_upgrade)

    backup_row = QHBoxLayout()
    backup_row.setSpacing(8)
    self._btn_site_backup = QPushButton("创建站点备份")
    self._btn_site_backup.setObjectName("BtnSecondary")
    apply_action_button_metrics(
        self._btn_site_backup,
        min_width=_RESTORE_WIDE_BUTTON_MIN_WIDTH,
    )
    self._btn_site_backup.clicked.connect(self._on_create_site_backup)
    backup_row.addWidget(self._btn_site_backup)
    self._restore_backup_lbl = QLabel("未选择恢复备份")
    self._restore_backup_lbl.setObjectName("MutedText")
    backup_row.addWidget(self._restore_backup_lbl, 1)
    self._btn_choose_restore = QPushButton("选择备份")
    self._btn_choose_restore.setObjectName("BtnSecondary")
    apply_action_button_metrics(
        self._btn_choose_restore,
        min_width=_RESTORE_BUTTON_MIN_WIDTH,
    )
    self._btn_choose_restore.clicked.connect(self._choose_restore_backup)
    backup_row.addWidget(self._btn_choose_restore)
    layout.addLayout(backup_row)

    restore_action_row = QHBoxLayout()
    restore_action_row.setSpacing(8)
    self._btn_verify_restore = QPushButton("校验备份")
    self._btn_verify_restore.setObjectName("BtnSecondary")
    apply_action_button_metrics(
        self._btn_verify_restore,
        min_width=_RESTORE_BUTTON_MIN_WIDTH,
    )
    self._btn_verify_restore.clicked.connect(self._on_verify_site_backup)
    restore_action_row.addWidget(self._btn_verify_restore)
    self._btn_preview_restore = QPushButton("预览恢复")
    self._btn_preview_restore.setObjectName("BtnSecondary")
    apply_action_button_metrics(
        self._btn_preview_restore,
        min_width=_RESTORE_BUTTON_MIN_WIDTH,
    )
    self._btn_preview_restore.clicked.connect(self._on_preview_site_restore)
    restore_action_row.addWidget(self._btn_preview_restore)
    self._btn_site_restore = QPushButton("恢复站点配置")
    self._btn_site_restore.setObjectName("BtnSecondary")
    apply_action_button_metrics(
        self._btn_site_restore,
        min_width=_RESTORE_WIDE_BUTTON_MIN_WIDTH,
    )
    self._btn_site_restore.clicked.connect(self._on_restore_site_backup)
    restore_action_row.addWidget(self._btn_site_restore)
    restore_action_row.addStretch()
    layout.addLayout(restore_action_row)

    restore_module_row = QHBoxLayout()
    restore_module_row.addWidget(QLabel("恢复模块:"))
    self._restore_config_chk = QCheckBox("配置")
    self._restore_config_chk.setChecked(
        get_gui_bool_default("deploy.restore_config_enabled")
    )
    restore_module_row.addWidget(self._restore_config_chk)
    self._restore_ops_chk = QCheckBox("运维数据")
    self._restore_ops_chk.setChecked(
        get_gui_bool_default("deploy.restore_ops_enabled")
    )
    restore_module_row.addWidget(self._restore_ops_chk)
    self._restore_weights_chk = QCheckBox("模型权重")
    self._restore_weights_chk.setChecked(
        get_gui_bool_default("deploy.restore_weights_enabled")
    )
    restore_module_row.addWidget(self._restore_weights_chk)
    restore_module_row.addStretch()
    layout.addLayout(restore_module_row)

    self._upgrade_progress = QProgressBar()
    self._upgrade_progress.setRange(0, 100)
    self._upgrade_progress.setValue(0)
    self._upgrade_progress.setVisible(False)
    self._upgrade_progress.setFixedHeight(6)
    self._upgrade_progress.setObjectName("DeployProgress")
    layout.addWidget(self._upgrade_progress)

    self._upgrade_log = QTextEdit()
    self._upgrade_log.setReadOnly(True)
    self._upgrade_log.setObjectName("CodeDisplay")
    layout.addWidget(self._upgrade_log, 1)
    return widget


def _mklbl(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("FormLabel")
    return label


def install_deploy_page_sections(page_cls) -> None:
    page_cls._build_ui = _build_ui
    page_cls._build_deploy_tab = _build_deploy_tab
    page_cls._build_trt_tab = _build_trt_tab
    page_cls._build_upgrade_tab = _build_upgrade_tab
    page_cls._mklbl = staticmethod(_mklbl)


__all__ = [
    "_build_deploy_tab",
    "_build_trt_tab",
    "_build_upgrade_tab",
    "_build_ui",
    "_mklbl",
    "install_deploy_page_sections",
]
