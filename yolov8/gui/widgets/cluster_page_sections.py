#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""UI sections extracted from ClusterPage."""
from __future__ import annotations

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
    QComboBox,
)


def _build_ui(self) -> None:
    root = QVBoxLayout(self)
    root.setContentsMargins(14, 14, 14, 14)
    root.setSpacing(10)

    title = QLabel("分布式集群管理中心")
    title.setObjectName("PageTitle")
    root.addWidget(title)

    tabs = QTabWidget()
    tabs.setObjectName("PageTab")
    tabs.addTab(self._build_nodes_tab(), "节点总览 & 任务分发")
    tabs.addTab(self._build_worker_tab(), "从机模式")
    tabs.addTab(self._build_security_tab(), "集群安全")
    tabs.addTab(self._build_resilience_tab(), "容灾监控与自愈")
    root.addWidget(tabs, 1)


# ... [保持 nodes, worker, security 标签页原有逻辑不变] ...



def _build_nodes_tab(self) -> QWidget:
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setSpacing(8)

    ctrl = QHBoxLayout()
    self._btn_start_disc = QPushButton("启动集群探测")
    self._btn_start_disc.setObjectName("BtnPrimary")
    self._btn_start_disc.setFixedWidth(130)
    self._btn_start_disc.clicked.connect(self._on_toggle_discovery)
    self._disc_status_lbl = QLabel("状态: 未启动")
    self._disc_status_lbl.setStyleSheet("color:#6B7280; font-size:11px;")
    ctrl.addWidget(self._btn_start_disc)
    ctrl.addWidget(self._disc_status_lbl)
    ctrl.addStretch()
    layout.addLayout(ctrl)

    self._node_table = QTableWidget()
    self._node_table.setColumnCount(8)
    self._node_table.setHorizontalHeaderLabels(
        ["主机名", "IP", "平台", "状态", "CPU%", "内存%", "GPU%", "GPU温度"]
    )
    self._node_table.horizontalHeader().setSectionResizeMode(
        0, QHeaderView.ResizeMode.Stretch
    )
    for col in range(1, 8):
        self._node_table.horizontalHeader().setSectionResizeMode(
            col, QHeaderView.ResizeMode.ResizeToContents
        )
    self._node_table.setAlternatingRowColors(True)
    self._node_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    self._node_table.setStyleSheet(
        "QTableWidget{background:#0D1117;color:#D1D5DB;border:none;font-size:11px;}"
        "QHeaderView::section{background:#161B22;color:#9CA3AF;border:none;padding:4px;}"
        "QTableWidget::item:alternate{background:#111827;}"
        "QTableWidget::item:selected{background:#1D4ED8;}"
    )
    layout.addWidget(self._node_table, 1)

    dispatch_box = QGroupBox("远程任务分发（主机模式）")
    dispatch_box.setStyleSheet(
        "QGroupBox{color:#9CA3AF;font-size:11px;"
        "border:1px solid #1F2937;border-radius:6px;"
        "margin-top:6px;padding:8px;}"
        "QGroupBox::title{subcontrol-origin:margin;left:8px;}"
    )
    dispatch_layout = QVBoxLayout(dispatch_box)
    dispatch_layout.setSpacing(8)

    target_row = QHBoxLayout()
    target_row.addWidget(self._lbl("目标节点 IP:"))
    self._target_ip_edit = QLineEdit()
    self._target_ip_edit.setPlaceholderText("从上方节点列表点击填充，或手动输入")
    self._target_ip_edit.setStyleSheet(
        "background:#111827;color:#D1D5DB;border:1px solid #1F2937;"
        "border-radius:4px;padding:4px;font-size:11px;"
    )
    target_row.addWidget(self._target_ip_edit, 1)
    dispatch_layout.addLayout(target_row)

    task_row = QHBoxLayout()
    task_row.addWidget(self._lbl("视频源:"))
    self._src_edit = QLineEdit()
    self._src_edit.setPlaceholderText("camera:0 / rtsp:// / 文件路径")
    self._src_edit.setStyleSheet(
        "background:#111827;color:#D1D5DB;border:1px solid #1F2937;"
        "border-radius:4px;padding:4px;font-size:11px;"
    )
    task_row.addWidget(self._src_edit, 1)
    task_row.addWidget(self._lbl("置信度:"))
    self._conf_spin = QDoubleSpinBox()
    self._conf_spin.setRange(0.01, 1.0)
    self._conf_spin.setValue(0.5)
    self._conf_spin.setDecimals(2)
    self._conf_spin.setFixedWidth(70)
    task_row.addWidget(self._conf_spin)
    dispatch_layout.addLayout(task_row)

    btn_row = QHBoxLayout()
    btn_ping = QPushButton("Ping 节点")
    btn_ping.setObjectName("BtnSecondary")
    btn_ping.setFixedWidth(100)
    btn_ping.clicked.connect(self._on_ping)
    self._btn_send_task = QPushButton("发送推理任务")
    self._btn_send_task.setObjectName("BtnPrimary")
    self._btn_send_task.setFixedWidth(130)
    self._btn_send_task.clicked.connect(self._on_send_task)
    self._btn_stop_task = QPushButton("停止任务")
    self._btn_stop_task.setObjectName("BtnSecondary")
    self._btn_stop_task.setFixedWidth(100)
    self._btn_stop_task.clicked.connect(self._on_stop_task)
    btn_row.addWidget(btn_ping)
    btn_row.addWidget(self._btn_send_task)
    btn_row.addWidget(self._btn_stop_task)
    btn_row.addStretch()
    dispatch_layout.addLayout(btn_row)

    self._task_log = QTextEdit()
    self._task_log.setReadOnly(True)
    self._task_log.setFixedHeight(80)
    self._task_log.setObjectName("CodeDisplay")
    self._task_log.setStyleSheet(
        "background:#080B14;color:#9CA3AF;font-family:'Cascadia Code','Consolas','Courier New';font-size:11px;border:none;"
    )
    dispatch_layout.addWidget(self._task_log)
    layout.addWidget(dispatch_box)

    self._node_table.cellDoubleClicked.connect(self._on_node_double_click)
    return widget


def _build_worker_tab(self) -> QWidget:
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setSpacing(12)

    desc = QLabel(
        "启动从机服务后，本机将监听端口 57422，等待主机推送推理任务。\n"
        "需要确保防火墙放行 UDP 57421 和 TCP 57422。"
    )
    desc.setStyleSheet("color:#6B7280; font-size:11px;")
    desc.setWordWrap(True)
    layout.addWidget(desc)

    self._btn_worker_start = QPushButton("启动从机服务")
    self._btn_worker_start.setObjectName("BtnPrimary")
    self._btn_worker_start.setFixedWidth(140)
    self._btn_worker_start.clicked.connect(self._on_toggle_worker)
    layout.addWidget(self._btn_worker_start)

    self._worker_log = QTextEdit()
    self._worker_log.setReadOnly(True)
    self._worker_log.setObjectName("CodeDisplay")
    self._worker_log.setStyleSheet(
        "background:#080B14;color:#9CA3AF;font-family:'Cascadia Code','Consolas','Courier New';font-size:11px;border:none;"
    )
    layout.addWidget(self._worker_log, 1)
    return widget


def _build_security_tab(self) -> QWidget:
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setSpacing(12)

    key_box = QGroupBox("通信密钥")
    key_box.setStyleSheet(
        "QGroupBox{color:#9CA3AF;font-size:11px;"
        "border:1px solid #1F2937;border-radius:6px;"
        "margin-top:6px;padding:8px;}"
        "QGroupBox::title{subcontrol-origin:margin;left:8px;}"
    )
    key_layout = QVBoxLayout(key_box)
    key_layout.setSpacing(8)

    key_row = QHBoxLayout()
    self._key_edit = QLineEdit()
    self._key_edit.setPlaceholderText("当前通信密钥（点击「加载」从数据库读取）")
    self._key_edit.setEchoMode(QLineEdit.EchoMode.Password)
    self._key_edit.setStyleSheet(
        "background:#111827;color:#D1D5DB;border:1px solid #1F2937;"
        "border-radius:4px;padding:4px;font-size:11px;"
    )
    key_row.addWidget(self._key_edit, 1)
    btn_load_key = QPushButton("加载")
    btn_load_key.setObjectName("BtnSecondary")
    btn_load_key.setFixedWidth(60)
    btn_load_key.clicked.connect(self._on_load_key)
    btn_gen_key = QPushButton("生成新密钥")
    btn_gen_key.setObjectName("BtnPrimary")
    btn_gen_key.setFixedWidth(110)
    btn_gen_key.clicked.connect(self._on_gen_key)
    key_row.addWidget(btn_load_key)
    key_row.addWidget(btn_gen_key)
    key_layout.addLayout(key_row)

    token_row = QHBoxLayout()
    self._token_edit = QLineEdit()
    self._token_edit.setPlaceholderText("YOLOv8-CLUSTER:: 配对令牌（导出后复制给从机）")
    self._token_edit.setStyleSheet(
        "background:#111827;color:#9CA3AF;border:1px solid #1F2937;"
        "border-radius:4px;padding:4px;font-size:10px;"
    )
    token_row.addWidget(self._token_edit, 1)
    btn_export = QPushButton("导出配对令牌")
    btn_export.setObjectName("BtnSecondary")
    btn_export.setFixedWidth(120)
    btn_export.clicked.connect(self._on_export_token)
    btn_import = QPushButton("导入配对令牌")
    btn_import.setObjectName("BtnSecondary")
    btn_import.setFixedWidth(120)
    btn_import.clicked.connect(self._on_import_token)
    token_row.addWidget(btn_export)
    token_row.addWidget(btn_import)
    key_layout.addLayout(token_row)
    layout.addWidget(key_box)

    mode_box = QGroupBox("安全等级 & IP 白名单")
    mode_box.setStyleSheet(key_box.styleSheet())
    mode_layout = QVBoxLayout(mode_box)
    mode_layout.setSpacing(8)

    mode_row = QHBoxLayout()
    mode_row.addWidget(self._lbl("安全等级:"))
    self._mode_combo = QComboBox()
    self._mode_combo.addItems(
        ["standard （仅密钥验证）", "strict （密钥 + IP 白名单）"]
    )
    self._mode_combo.setFixedWidth(240)
    btn_save_mode = QPushButton("保存")
    btn_save_mode.setObjectName("BtnSecondary")
    btn_save_mode.setFixedWidth(60)
    btn_save_mode.clicked.connect(self._on_save_mode)
    mode_row.addWidget(self._mode_combo)
    mode_row.addWidget(btn_save_mode)
    mode_row.addStretch()
    mode_layout.addLayout(mode_row)

    wl_row = QHBoxLayout()
    self._wl_edit = QLineEdit()
    self._wl_edit.setPlaceholderText("输入 IP 地址（如 192.168.1.100）")
    self._wl_edit.setStyleSheet(
        "background:#111827;color:#D1D5DB;border:1px solid #1F2937;"
        "border-radius:4px;padding:4px;font-size:11px;"
    )
    wl_row.addWidget(self._wl_edit, 1)
    btn_add_ip = QPushButton("添加 IP")
    btn_add_ip.setObjectName("BtnSecondary")
    btn_add_ip.setFixedWidth(80)
    btn_add_ip.clicked.connect(self._on_add_ip)
    btn_rm_ip = QPushButton("移除 IP")
    btn_rm_ip.setObjectName("BtnSecondary")
    btn_rm_ip.setFixedWidth(80)
    btn_rm_ip.clicked.connect(self._on_remove_ip)
    btn_load_wl = QPushButton("加载白名单")
    btn_load_wl.setObjectName("BtnSecondary")
    btn_load_wl.setFixedWidth(100)
    btn_load_wl.clicked.connect(self._on_load_whitelist)
    wl_row.addWidget(btn_add_ip)
    wl_row.addWidget(btn_rm_ip)
    wl_row.addWidget(btn_load_wl)
    mode_layout.addLayout(wl_row)

    self._wl_list = QTextEdit()
    self._wl_list.setReadOnly(True)
    self._wl_list.setFixedHeight(60)
    self._wl_list.setStyleSheet(
        "background:#111827;color:#D1D5DB;border:none;font-size:11px;"
    )
    mode_layout.addWidget(self._wl_list)
    layout.addWidget(mode_box)

    audit_box = QGroupBox("集群访问审计日志（最近 50 条）")
    audit_box.setStyleSheet(key_box.styleSheet())
    audit_layout = QVBoxLayout(audit_box)
    audit_layout.setSpacing(6)

    btn_refresh_audit = QPushButton("刷新审计日志")
    btn_refresh_audit.setObjectName("BtnSecondary")
    btn_refresh_audit.setFixedWidth(130)
    btn_refresh_audit.clicked.connect(self._on_refresh_audit)
    audit_layout.addWidget(btn_refresh_audit)

    self._audit_table = QTableWidget()
    self._audit_table.setColumnCount(4)
    self._audit_table.setHorizontalHeaderLabels(["时间", "IP", "状态", "详情"])
    self._audit_table.horizontalHeader().setSectionResizeMode(
        3, QHeaderView.ResizeMode.Stretch
    )
    self._audit_table.setAlternatingRowColors(True)
    self._audit_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    self._audit_table.setStyleSheet(
        "QTableWidget{background:#0D1117;color:#D1D5DB;border:none;font-size:11px;}"
        "QHeaderView::section{background:#161B22;color:#9CA3AF;border:none;padding:4px;}"
        "QTableWidget::item:alternate{background:#111827;}"
        "QTableWidget::item[data-status='BLOCKED']{color:#EF4444;}"
    )
    audit_layout.addWidget(self._audit_table, 1)
    layout.addWidget(audit_box, 1)

    QTimer.singleShot(300, self._on_load_security_config)
    return widget


def _lbl(text: str) -> QLabel:
    label = QLabel(text)
    label.setStyleSheet("color:#9CA3AF; font-size:11px;")
    return label


def _build_resilience_tab(self) -> QWidget:
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setSpacing(10)

    # 1. 顶部数据卡片 (自愈与熔断概览)
    stats_layout = QHBoxLayout()
    self._lbl_total_recoveries = QLabel("累计自愈抢修次数: 0")
    self._lbl_total_recoveries.setStyleSheet("color:#10B981; font-weight:bold; font-size:11px;")
    self._lbl_fused_count = QLabel("当前处于熔断挂起流数: 0")
    self._lbl_fused_count.setStyleSheet("color:#EF4444; font-weight:bold; font-size:11px;")
    btn_refresh = QPushButton("手动刷新数据")
    btn_refresh.setObjectName("BtnSecondary")
    btn_refresh.setFixedWidth(100)
    btn_refresh.clicked.connect(self._on_refresh_resilience_data)
    
    stats_layout.addWidget(self._lbl_total_recoveries)
    stats_layout.addWidget(self._lbl_fused_count)
    stats_layout.addStretch()
    stats_layout.addWidget(btn_refresh)
    layout.addLayout(stats_layout)

    # 2. 两个主视图：左侧展示任务高可用拓扑，右侧展示流健康与熔断
    main_split = QHBoxLayout()
    
    # ── 左侧：任务漂移拓扑
    left_box = QGroupBox("活动任务高可用拓扑 (HA Topology)")
    left_box.setStyleSheet(
        "QGroupBox{color:#9CA3AF;font-size:11px;"
        "border:1px solid #1F2937;border-radius:6px;"
        "margin-top:6px;padding:8px;}"
        "QGroupBox::title{subcontrol-origin:margin;left:8px;}"
    )
    left_layout = QVBoxLayout(left_box)
    
    self._ha_task_table = QTableWidget()
    self._ha_task_table.setColumnCount(4)
    self._ha_task_table.setHorizontalHeaderLabels(["任务 ID", "指派 IP", "活性状态", "错误详情"])
    self._ha_task_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    self._ha_task_table.setStyleSheet(
        "QTableWidget{background:#0D1117;color:#D1D5DB;border:none;font-size:11px;}"
        "QHeaderView::section{background:#161B22;color:#9CA3AF;border:none;padding:4px;}"
        "QTableWidget::item:alternate{background:#111827;}"
        "QTableWidget::item:selected{background:#1D4ED8;}"
    )
    self._ha_task_table.setAlternatingRowColors(True)
    self._ha_task_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    left_layout.addWidget(self._ha_task_table)
    main_split.addWidget(left_box, 1)

    # ── 右侧：流线程监控与熔断复位
    right_box = QGroupBox("流线程心跳监测与自愈熔断")
    right_box.setStyleSheet(left_box.styleSheet())
    right_layout = QVBoxLayout(right_box)
    
    self._thread_health_table = QTableWidget()
    self._thread_health_table.setColumnCount(3)
    self._thread_health_table.setHorizontalHeaderLabels(["流线程 ID", "最近更新", "自愈熔断状态"])
    self._thread_health_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    self._thread_health_table.setStyleSheet(self._ha_task_table.styleSheet())
    self._thread_health_table.setAlternatingRowColors(True)
    self._thread_health_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    right_layout.addWidget(self._thread_health_table, 1)
    
    # 复位控制区域
    reset_ctrl = QHBoxLayout()
    self._reset_thread_id_edit = QLineEdit()
    self._reset_thread_id_edit.setPlaceholderText("选择上方流线程，或手动输入线程 ID")
    self._reset_thread_id_edit.setStyleSheet(
        "background:#111827;color:#D1D5DB;border:1px solid #1F2937;"
        "border-radius:4px;padding:4px;font-size:11px;"
    )
    btn_reset_breaker = QPushButton("复位熔断器（一键上线）")
    btn_reset_breaker.setObjectName("BtnPrimary")
    btn_reset_breaker.setFixedWidth(160)
    btn_reset_breaker.clicked.connect(self._on_reset_breaker)
    
    reset_ctrl.addWidget(self._reset_thread_id_edit, 1)
    reset_ctrl.addWidget(btn_reset_breaker)
    right_layout.addLayout(reset_ctrl)
    
    main_split.addWidget(right_box, 1)
    layout.addLayout(main_split, 1)
    
    # 单击流线程列表自动填充输入框
    self._thread_health_table.cellClicked.connect(self._on_thread_health_clicked)

    # 设置定时自动刷新大屏数据 (每 2 秒)
    self._resilience_timer = QTimer(self)
    self._resilience_timer.timeout.connect(self._on_refresh_resilience_data)
    self._resilience_timer.start(2000)

    return widget


def _on_thread_health_clicked(self, row: int, _col: int) -> None:
    item = self._thread_health_table.item(row, 0)
    if item:
        self._reset_thread_id_edit.setText(item.text())


def install_cluster_page_sections(page_cls) -> None:
    page_cls._build_ui = _build_ui
    page_cls._build_nodes_tab = _build_nodes_tab
    page_cls._build_worker_tab = _build_worker_tab
    page_cls._build_security_tab = _build_security_tab
    page_cls._build_resilience_tab = _build_resilience_tab
    page_cls._on_thread_health_clicked = _on_thread_health_clicked
    page_cls._lbl = staticmethod(_lbl)


__all__ = [
    "_build_nodes_tab",
    "_build_security_tab",
    "_build_ui",
    "_build_worker_tab",
    "_build_resilience_tab",
    "_on_thread_health_clicked",
    "_lbl",
    "install_cluster_page_sections",
]

