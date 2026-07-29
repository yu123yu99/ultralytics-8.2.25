#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""UI/retention sections extracted from AuditLogPage."""
from __future__ import annotations

import logging

from PySide6.QtCore import QDate, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDateEdit,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from yolov8.gui.widgets.audit_log_page_helpers import _SummaryCard, _make_table
from yolov8.gui.widgets.gui_defaults import get_gui_float_default, get_gui_int_default
from yolov8.gui.widgets.responsive_layout import ResponsiveFlowLayout


logger = logging.getLogger(__name__)

class _RetentionRunThread(QThread):
    done = Signal(dict)

    def run(self) -> None:
        from yolov8.core.data_retention_manager import DataRetentionManager

        stats = DataRetentionManager.instance().run_now()
        self.done.emit(
            {
                "deleted_files": stats.deleted_files,
                "deleted_gb": stats.deleted_gb,
                "orphan": stats.orphan_records_cleaned,
                "free_gb": stats.free_gb,
                "error": stats.error_msg,
            }
        )


def _setup_ui(self) -> None:
    self.setObjectName("AuditLogPage")
    root = QVBoxLayout(self)
    root.setContentsMargins(16, 16, 16, 16)
    root.setSpacing(12)

    # ── 顶部标题栏 ──
    title_row = QHBoxLayout()
    icon = QLabel("📋")
    icon.setObjectName("AuditLogIcon")
    title = QLabel("工业巡检审计日志")
    title.setObjectName("AuditLogPageTitle")
    subtitle = QLabel("全量事件追溯 · 时序数据库")
    subtitle.setObjectName("SecondaryText")
    sub_col = QVBoxLayout()
    sub_col.setSpacing(0)
    sub_col.addWidget(title)
    sub_col.addWidget(subtitle)
    title_row.addWidget(icon)
    title_row.addSpacing(8)
    title_row.addLayout(sub_col)
    title_row.addStretch()
    root.addLayout(title_row)

    # ── 统计摘要卡片行 ──
    self._card_alerts = _SummaryCard("报警次数", "—", "AuditLogMetricDanger")
    self._card_frames = _SummaryCard("检测帧数", "—", "AuditLogMetricInfo")
    self._card_avg_ms = _SummaryCard("平均推理", "—", "AuditLogMetricSuccess")
    self._card_ops = _SummaryCard("协议操作", "—", "AuditLogMetricWarning")
    self._card_ops_events = _SummaryCard("运维事件", "—", "AuditLogMetricInfo")
    card_row = QHBoxLayout()
    for card in [
        self._card_alerts,
        self._card_frames,
        self._card_avg_ms,
        self._card_ops,
        self._card_ops_events,
    ]:
        card_row.addWidget(card)
    root.addLayout(card_row)

    # ── 查询控制栏 ──
    ctrl = ResponsiveFlowLayout(horizontal_spacing=10, vertical_spacing=8)

    ctrl.addWidget(QLabel("开始日期："))
    self._date_start = QDateEdit(QDate.currentDate().addDays(-1))
    self._date_start.setCalendarPopup(True)
    self._date_start.setObjectName("AuditLogDateInput")
    ctrl.addWidget(self._date_start)

    ctrl.addWidget(QLabel("结束日期："))
    self._date_end = QDateEdit(QDate.currentDate())
    self._date_end.setCalendarPopup(True)
    self._date_end.setObjectName("AuditLogDateInput")
    ctrl.addWidget(self._date_end)

    ctrl.addWidget(QLabel("协议过滤："))
    self._proto_combo = QComboBox()
    self._proto_combo.addItems(["全部", "modbus", "mqtt"])
    self._proto_combo.setObjectName("AuditLogProtocolCombo")
    ctrl.addWidget(self._proto_combo)

    self._btn_query = QPushButton("🔍 查询")
    self._btn_query.setObjectName("BtnPrimary")
    self._btn_query.clicked.connect(self._on_query)
    ctrl.addWidget(self._btn_query)

    self._btn_export = QPushButton("📥 导出 CSV")
    self._btn_export.setObjectName("BtnSecondary")
    self._btn_export.clicked.connect(self._on_export)
    ctrl.addWidget(self._btn_export)

    self._btn_review_report = QPushButton("导出复盘报告")
    self._btn_review_report.setObjectName("BtnSecondary")
    self._btn_review_report.clicked.connect(self._on_export_review_report)
    ctrl.addWidget(self._btn_review_report)
    self._btn_create_ticket = QPushButton("生成工单")
    self._btn_create_ticket.setObjectName("BtnPrimary")
    self._btn_create_ticket.clicked.connect(self._on_create_ticket_from_alert)
    ctrl.addWidget(self._btn_create_ticket)
    self._btn_resolve_ticket = QPushButton("标记已处置")
    self._btn_resolve_ticket.setObjectName("BtnPrimary")
    self._btn_resolve_ticket.clicked.connect(self._on_mark_ticket_resolved)
    ctrl.addWidget(self._btn_resolve_ticket)
    self._btn_false_positive = QPushButton("标记误报")
    self._btn_false_positive.setObjectName("BtnDanger")
    self._btn_false_positive.clicked.connect(self._on_mark_ticket_false_positive)
    ctrl.addWidget(self._btn_false_positive)

    root.addLayout(ctrl)

    # ── Tab 表格区域 ──
    self._tabs = QTabWidget()
    self._tabs.setObjectName("AuditLogTabs")

    self._tbl_alerts = _make_table(
        [
            "ID",
            "时间",
            "摄像头",
            "规则名称",
            "命中数量",
            "命中类别",
            "已执行动作",
            "Modbus 地址",
            "MQTT 主题",
            "取证状态",
            "录像",
            "失败原因",
        ]
    )
    self._tabs.addTab(self._tbl_alerts, "🔴 报警事件")

    self._tbl_dets = _make_table(
        ["ID", "时间", "帧编号", "目标总数", "类别摘要", "推理耗时(ms)"]
    )
    self._tabs.addTab(self._tbl_dets, "📊 检测统计")

    self._tbl_ops = _make_table(
        ["ID", "时间", "协议", "操作类型", "目标地址", "数据内容", "是否成功"]
    )
    self._tabs.addTab(self._tbl_ops, "🔌 协议操作")

    self._tbl_ops_events = _make_table(
        [
            "ID",
            "时间",
            "事件类型",
            "状态",
            "操作人",
            "请求模型",
            "原模型",
            "恢复模型",
            "错误/详情",
            "关联ID",
        ]
    )
    self._tabs.addTab(self._tbl_ops_events, "🛡 运维事件")

    self._tbl_tickets = _make_table(
        ["工单ID", "告警ID", "状态", "严重级", "负责人", "是否误报", "更新时间", "备注"]
    )
    self._tabs.addTab(self._tbl_tickets, "🧾 工单闭环")

    self._tabs.addTab(self._build_storage_tab(), "💾 存储配额")
    root.addWidget(self._tabs, 1)

    # ── NVR 取证控制台 ──
    nvr_box = QGroupBox("🏆 NVR 事故取证录像系统")
    nvr_box.setObjectName("AuditLogGroup")
    nvr_lay = QHBoxLayout(nvr_box)
    nvr_lay.setSpacing(16)

    self._nvr_chk = QCheckBox("开启录像取证")
    self._nvr_chk.setObjectName("AuditLogNvrCheck")
    self._nvr_chk.toggled.connect(self._on_nvr_toggle)
    nvr_lay.addWidget(self._nvr_chk)

    self._nvr_buf_lbl = QLabel("缓冲帧数: 0")
    self._nvr_buf_lbl.setObjectName("MutedText")
    nvr_lay.addWidget(self._nvr_buf_lbl)

    self._nvr_dir_lbl = QLabel("录像目录: data/nvr_clips")
    self._nvr_dir_lbl.setObjectName("MutedText")
    nvr_lay.addWidget(self._nvr_dir_lbl, 1)

    btn_open_dir = QPushButton("📂 打开目录")
    btn_open_dir.setObjectName("BtnSecondary")
    btn_open_dir.clicked.connect(self._on_open_clips_dir)
    nvr_lay.addWidget(btn_open_dir)

    root.addWidget(nvr_box)

    self._nvr_timer = QTimer(self)
    self._nvr_timer.timeout.connect(self._refresh_nvr_stats)
    self._nvr_timer.start(get_gui_int_default("audit_log.nvr_refresh_interval_ms"))

    self._audit_delivery_lbl = QLabel(
        "审计写入: 尚未启动 | 待处理: 0 | 重试: 0 | 失败: 0 | 丢弃: 0"
    )
    self._audit_delivery_lbl.setObjectName("MutedText")
    root.addWidget(self._audit_delivery_lbl)

    self._status_lbl = QLabel("就绪：选择时间范围后点击查询")
    self._status_lbl.setObjectName("MutedText")
    root.addWidget(self._status_lbl)
    self._btn_query.setFocus()


def _build_storage_tab(self) -> QWidget:
    """构建存储配额标签页控件。"""
    page = QWidget()
    page.setObjectName("AuditLogStorageTab")
    lay = QVBoxLayout(page)
    lay.setContentsMargins(12, 12, 12, 12)
    lay.setSpacing(10)

    info_box = QGroupBox("磁盘用量（录像目录）")
    info_box.setObjectName("AuditLogGroup")
    info_lay = QVBoxLayout(info_box)

    self._storage_bar = QProgressBar()
    self._storage_bar.setObjectName("AuditLogStorageBar")
    self._storage_bar.setRange(0, 100)
    self._storage_bar.setValue(0)
    self._storage_bar.setTextVisible(True)
    info_lay.addWidget(self._storage_bar)

    self._storage_detail_lbl = QLabel("--")
    self._storage_detail_lbl.setObjectName("MutedText")
    info_lay.addWidget(self._storage_detail_lbl)
    lay.addWidget(info_box)

    policy_box = QGroupBox("清理策略（实时从配置读取）")
    policy_box.setObjectName("AuditLogGroup")
    policy_form = QFormLayout(policy_box)
    policy_form.setSpacing(8)

    self._ret_maxdays = QSpinBox()
    self._ret_maxdays.setObjectName("AuditLogRetentionSpin")
    self._ret_maxdays.setRange(1, 3650)
    self._ret_maxdays.setValue(get_gui_int_default("audit_log.retention_max_days"))
    self._ret_maxdays.setSuffix(" 天")
    self._ret_maxdays.setToolTip("超过此天数的取证录像将被自动删除")

    self._ret_mingb = QDoubleSpinBox()
    self._ret_mingb.setObjectName("AuditLogRetentionSpin")
    self._ret_mingb.setRange(0.5, 9999.0)
    self._ret_mingb.setDecimals(1)
    self._ret_mingb.setValue(get_gui_float_default("audit_log.retention_min_free_gb"))
    self._ret_mingb.setSuffix(" GB")
    self._ret_mingb.setToolTip("磁盘剩余空间低于此值时，从最旧录像开始删除")

    self._ret_interval = QDoubleSpinBox()
    self._ret_interval.setObjectName("AuditLogRetentionSpin")
    self._ret_interval.setRange(0.1, 168.0)
    self._ret_interval.setDecimals(1)
    self._ret_interval.setValue(get_gui_float_default("audit_log.retention_check_interval_h"))
    self._ret_interval.setSuffix(" 小时")

    policy_form.addRow("最大保留天数:", self._ret_maxdays)
    policy_form.addRow("安全磁盘阈值:", self._ret_mingb)
    policy_form.addRow("巡检间隔:", self._ret_interval)

    self._ret_save_btn = QPushButton("💾 保存策略配置")
    self._ret_save_btn.setObjectName("BtnPrimary")
    self._ret_save_btn.clicked.connect(self._on_retention_save)
    policy_form.addRow("", self._ret_save_btn)
    lay.addWidget(policy_box)

    action_row = QHBoxLayout()
    self._ret_run_btn = QPushButton("🗑 立即执行清理")
    self._ret_run_btn.setObjectName("BtnDanger")
    self._ret_run_btn.clicked.connect(self._on_retention_run_now)
    action_row.addWidget(self._ret_run_btn)
    action_row.addStretch()
    lay.addLayout(action_row)

    self._ret_log = QLabel("尚未执行巡检，点击「立即执行清理」可手动触发一次。")
    self._ret_log.setObjectName("AuditLogRetentionLog")
    self._ret_log.setWordWrap(True)
    lay.addWidget(self._ret_log)
    lay.addStretch()

    self._ret_refresh_timer = QTimer(self)
    self._ret_refresh_timer.timeout.connect(self._refresh_storage_panel)
    self._ret_refresh_timer.start(get_gui_int_default("audit_log.storage_refresh_interval_ms"))
    self._load_retention_cfg()
    return page


def _load_retention_cfg(self) -> None:
    """从 config.yaml 读取存储策略配置填充控件。"""
    try:
        from yolov8.config.config_utils import GUIConfigManager

        cfg = GUIConfigManager()
        self._ret_maxdays.setValue(
            int(cfg.get("retention.max_days", get_gui_int_default("audit_log.retention_max_days")))
        )
        self._ret_mingb.setValue(
            float(cfg.get("retention.min_free_gb", get_gui_float_default("audit_log.retention_min_free_gb")))
        )
        self._ret_interval.setValue(
            float(cfg.get("retention.check_interval_h", get_gui_float_default("audit_log.retention_check_interval_h")))
        )
    except Exception as exc:
        logger.warning("Failed to load audit retention settings: %s", exc)


def _on_retention_save(self) -> None:
    """保存存储策略配置到 config.yaml。"""
    try:
        from yolov8.config.config_utils import GUIConfigManager

        cfg = GUIConfigManager()
        cfg.set("retention.max_days", self._ret_maxdays.value())
        cfg.set("retention.min_free_gb", self._ret_mingb.value())
        cfg.set("retention.check_interval_h", self._ret_interval.value())
        cfg.save()
        self._ret_log.setText("✅ 策略配置已保存，下次巡检将按新策略执行。")
    except Exception as exc:
        self._ret_log.setText(f"❌ 保存失败: {exc}")


def _on_retention_run_now(self) -> None:
    """手动触发一次存储巡检（后台线程）。"""
    self._ret_run_btn.setEnabled(False)
    self._ret_log.setText("🔄 正在执行存储巡检，请稍候…")

    self._ret_thread = _RetentionRunThread(self)
    self._ret_thread.done.connect(self._on_retention_done)
    self._ret_thread.start()


def _on_retention_done(self, result: dict) -> None:
    self._ret_run_btn.setEnabled(True)
    if result["error"]:
        self._ret_log.setText(f"❌ 巡检异常: {result['error']}")
    else:
        self._ret_log.setText(
            f"✅ 巡检完成 — "
            f"删除 {result['deleted_files']} 个文件（{result['deleted_gb']:.3f} GB），"
            f"孤立记录 {result['orphan']} 条，"
            f"当前磁盘剩余 {result['free_gb']:.1f} GB"
        )
    self._refresh_storage_panel()


def _refresh_storage_panel(self) -> None:
    """定时（5s）刷新磁盘用量进度条。"""
    try:
        from yolov8.core.data_retention_manager import DataRetentionManager

        stats = DataRetentionManager.instance().get_storage_stats()
        if stats["total_gb"] > 0:
            pct = int(stats["used_gb"] / stats["total_gb"] * 100)
            self._storage_bar.setValue(pct)
            self._storage_bar.setFormat(
                f"{pct}%  （已用 {stats['used_gb']:.1f} GB / 总 {stats['total_gb']:.1f} GB）"
            )
            self._storage_detail_lbl.setText(
                f"录像目录: {stats['clip_dir']}  |  "
                f"录像文件: {stats['clip_count']} 个（{stats['clip_size_gb']:.2f} GB）  |  "
                f"剩余: {stats['free_gb']:.1f} GB"
            )
    except Exception as exc:
        logger.debug("Failed to refresh audit storage statistics: %s", exc)


def install_audit_log_page_sections(page_cls) -> None:
    page_cls._setup_ui = _setup_ui
    page_cls._build_storage_tab = _build_storage_tab
    page_cls._load_retention_cfg = _load_retention_cfg
    page_cls._on_retention_save = _on_retention_save
    page_cls._on_retention_run_now = _on_retention_run_now
    page_cls._on_retention_done = _on_retention_done
    page_cls._refresh_storage_panel = _refresh_storage_panel


__all__ = [
    "_RetentionRunThread",
    "_build_storage_tab",
    "_load_retention_cfg",
    "_on_retention_done",
    "_on_retention_run_now",
    "_on_retention_save",
    "_refresh_storage_panel",
    "_setup_ui",
    "install_audit_log_page_sections",
]
