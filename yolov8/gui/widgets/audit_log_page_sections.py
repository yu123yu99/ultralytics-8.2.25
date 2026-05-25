#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""UI/retention sections extracted from AuditLogPage."""
from __future__ import annotations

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

_BG = "#0D1117"
_SURFACE = "#161B22"
_BORDER = "#30363D"
_CYAN = "#58A6FF"
_GREEN = "#3FB950"
_YELLOW = "#D29922"
_RED = "#F85149"
_TEXT = "#E6EDF3"
_TEXT_DIM = "#8B949E"
_CARD_BG = "#1C2128"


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
    self.setStyleSheet(f"background: {_BG}; color: {_TEXT};")
    root = QVBoxLayout(self)
    root.setContentsMargins(16, 16, 16, 16)
    root.setSpacing(12)

    # ── 顶部标题栏 ──
    title_row = QHBoxLayout()
    icon = QLabel("📋")
    icon.setStyleSheet("font-size: 22px; background: transparent;")
    title = QLabel("工业巡检审计日志")
    title.setStyleSheet(
        f"color: {_TEXT}; font-size: 18px; font-weight: 700; background: transparent;"
    )
    subtitle = QLabel("全量事件追溯 · 时序数据库")
    subtitle.setStyleSheet(
        f"color: {_TEXT_DIM}; font-size: 11px; background: transparent;"
    )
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
    self._card_alerts = _SummaryCard("报警次数", "—", _RED)
    self._card_frames = _SummaryCard("检测帧数", "—", _CYAN)
    self._card_avg_ms = _SummaryCard("平均推理", "—", _GREEN)
    self._card_ops = _SummaryCard("协议操作", "—", _YELLOW)
    card_row = QHBoxLayout()
    for card in [
        self._card_alerts,
        self._card_frames,
        self._card_avg_ms,
        self._card_ops,
    ]:
        card_row.addWidget(card)
    root.addLayout(card_row)

    # ── 查询控制栏 ──
    ctrl = QHBoxLayout()
    ctrl.setSpacing(10)

    ctrl.addWidget(QLabel("开始日期："))
    self._date_start = QDateEdit(QDate.currentDate().addDays(-1))
    self._date_start.setCalendarPopup(True)
    self._date_start.setStyleSheet(self._input_style())
    ctrl.addWidget(self._date_start)

    ctrl.addWidget(QLabel("结束日期："))
    self._date_end = QDateEdit(QDate.currentDate())
    self._date_end.setCalendarPopup(True)
    self._date_end.setStyleSheet(self._input_style())
    ctrl.addWidget(self._date_end)

    ctrl.addWidget(QLabel("协议过滤："))
    self._proto_combo = QComboBox()
    self._proto_combo.addItems(["全部", "modbus", "mqtt"])
    self._proto_combo.setStyleSheet(self._input_style())
    ctrl.addWidget(self._proto_combo)

    self._btn_query = QPushButton("🔍 查询")
    self._btn_query.setStyleSheet(self._btn_style(_CYAN))
    self._btn_query.clicked.connect(self._on_query)
    ctrl.addWidget(self._btn_query)

    self._btn_export = QPushButton("📥 导出 CSV")
    self._btn_export.setStyleSheet(self._btn_style(_GREEN))
    self._btn_export.clicked.connect(self._on_export)
    ctrl.addWidget(self._btn_export)

    self._btn_review_report = QPushButton("导出复盘报告")
    self._btn_review_report.setStyleSheet(self._btn_style(_YELLOW))
    self._btn_review_report.clicked.connect(self._on_export_review_report)
    ctrl.addWidget(self._btn_review_report)
    self._btn_create_ticket = QPushButton("生成工单")
    self._btn_create_ticket.setStyleSheet(self._btn_style(_CYAN))
    self._btn_create_ticket.clicked.connect(self._on_create_ticket_from_alert)
    ctrl.addWidget(self._btn_create_ticket)
    self._btn_resolve_ticket = QPushButton("标记已处置")
    self._btn_resolve_ticket.setStyleSheet(self._btn_style(_GREEN))
    self._btn_resolve_ticket.clicked.connect(self._on_mark_ticket_resolved)
    ctrl.addWidget(self._btn_resolve_ticket)
    self._btn_false_positive = QPushButton("标记误报")
    self._btn_false_positive.setStyleSheet(self._btn_style(_RED))
    self._btn_false_positive.clicked.connect(self._on_mark_ticket_false_positive)
    ctrl.addWidget(self._btn_false_positive)

    ctrl.addStretch()
    root.addLayout(ctrl)

    # ── Tab 表格区域 ──
    self._tabs = QTabWidget()
    self._tabs.setStyleSheet(
        f"""
            QTabWidget::pane {{
                background: {_SURFACE};
                border: 1px solid {_BORDER};
                border-radius: 8px;
            }}
            QTabBar::tab {{
                background: {_CARD_BG};
                color: {_TEXT_DIM};
                padding: 8px 18px;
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

    self._tbl_alerts = _make_table(
        [
            "ID",
            "时间",
            "规则名称",
            "命中数量",
            "命中类别",
            "已执行动作",
            "Modbus 地址",
            "MQTT 主题",
            "录像取证",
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

    self._tbl_tickets = _make_table(
        ["工单ID", "告警ID", "状态", "严重级", "负责人", "是否误报", "更新时间", "备注"]
    )
    self._tabs.addTab(self._tbl_tickets, "🧾 工单闭环")

    self._tabs.addTab(self._build_storage_tab(), "💾 存储配额")
    root.addWidget(self._tabs, 1)

    # ── NVR 取证控制台 ──
    nvr_box = QGroupBox("🏆 NVR 事故取证录像系统")
    nvr_box.setStyleSheet(
        f"QGroupBox {{ color:{_CYAN}; border:1px solid {_BORDER}; border-radius:8px;"
        f" margin-top:6px; padding:10px; font-size:11px; font-weight:600; }}"
        f" QGroupBox::title {{ subcontrol-position:top left; padding:0 6px; }}"
    )
    nvr_lay = QHBoxLayout(nvr_box)
    nvr_lay.setSpacing(16)

    self._nvr_chk = QCheckBox("开启录像取证")
    self._nvr_chk.setStyleSheet(f"color:{_GREEN}; font-weight:bold;")
    self._nvr_chk.toggled.connect(self._on_nvr_toggle)
    nvr_lay.addWidget(self._nvr_chk)

    self._nvr_buf_lbl = QLabel("缓冲帧数: 0")
    self._nvr_buf_lbl.setStyleSheet(f"color:{_TEXT_DIM}; font-size:11px;")
    nvr_lay.addWidget(self._nvr_buf_lbl)

    self._nvr_dir_lbl = QLabel("录像目录: data/nvr_clips")
    self._nvr_dir_lbl.setStyleSheet(f"color:{_TEXT_DIM}; font-size:10px;")
    nvr_lay.addWidget(self._nvr_dir_lbl, 1)

    btn_open_dir = QPushButton("📂 打开目录")
    btn_open_dir.setStyleSheet(self._btn_style(_CYAN))
    btn_open_dir.clicked.connect(self._on_open_clips_dir)
    nvr_lay.addWidget(btn_open_dir)

    root.addWidget(nvr_box)

    self._nvr_timer = QTimer(self)
    self._nvr_timer.timeout.connect(self._refresh_nvr_stats)
    self._nvr_timer.start(get_gui_int_default("audit_log.nvr_refresh_interval_ms"))

    self._status_lbl = QLabel("就绪：选择时间范围后点击查询")
    self._status_lbl.setStyleSheet(
        f"color: {_TEXT_DIM}; font-size: 11px; background: transparent;"
    )
    root.addWidget(self._status_lbl)


def _input_style(self) -> str:
    return f"""
        background: {_CARD_BG}; color: {_TEXT};
        border: 1px solid {_BORDER}; border-radius: 6px;
        padding: 4px 8px; min-width: 110px;
    """


def _btn_style(self, color: str) -> str:
    return f"""
        QPushButton {{
            background: {color}22; color: {color};
            border: 1px solid {color}55; border-radius: 6px;
            padding: 6px 14px; font-size: 12px; font-weight: 600;
        }}
        QPushButton:hover {{ background: {color}44; }}
        QPushButton:pressed {{ background: {color}66; }}
    """


def _build_storage_tab(self) -> QWidget:
    """构建存储配额标签页控件。"""
    page = QWidget()
    lay = QVBoxLayout(page)
    lay.setContentsMargins(12, 12, 12, 12)
    lay.setSpacing(10)

    info_box = QGroupBox("磁盘用量（录像目录）")
    info_box.setStyleSheet(
        f"QGroupBox {{ color:{_CYAN}; border:1px solid {_BORDER}; border-radius:8px;"
        f" margin-top:8px; padding:10px; font-size:11px; font-weight:600; }}"
        f" QGroupBox::title {{ subcontrol-position:top left; padding:0 6px; }}"
    )
    info_lay = QVBoxLayout(info_box)

    self._storage_bar = QProgressBar()
    self._storage_bar.setRange(0, 100)
    self._storage_bar.setValue(0)
    self._storage_bar.setTextVisible(True)
    self._storage_bar.setStyleSheet(
        f"QProgressBar {{ border:1px solid {_BORDER}; border-radius:4px; "
        f"background:{_SURFACE}; color:{_TEXT}; text-align:center; height:20px; }}"
        f"QProgressBar::chunk {{ background: qlineargradient(x1:0,y1:0,x2:1,y2:0, "
        f"stop:0 {_CYAN}, stop:1 #7C3AED); border-radius:4px; }}"
    )
    info_lay.addWidget(self._storage_bar)

    self._storage_detail_lbl = QLabel("--")
    self._storage_detail_lbl.setStyleSheet(f"color:{_TEXT_DIM}; font-size:11px;")
    info_lay.addWidget(self._storage_detail_lbl)
    lay.addWidget(info_box)

    policy_box = QGroupBox("清理策略（实时从配置读取）")
    policy_box.setStyleSheet(
        f"QGroupBox {{ color:{_CYAN}; border:1px solid {_BORDER}; border-radius:8px;"
        f" margin-top:8px; padding:10px; font-size:11px; font-weight:600; }}"
        f" QGroupBox::title {{ subcontrol-position:top left; padding:0 6px; }}"
    )
    policy_form = QFormLayout(policy_box)
    policy_form.setSpacing(8)

    self._ret_maxdays = QSpinBox()
    self._ret_maxdays.setRange(1, 3650)
    self._ret_maxdays.setValue(get_gui_int_default("audit_log.retention_max_days"))
    self._ret_maxdays.setSuffix(" 天")
    self._ret_maxdays.setToolTip("超过此天数的取证录像将被自动删除")

    self._ret_mingb = QDoubleSpinBox()
    self._ret_mingb.setRange(0.5, 9999.0)
    self._ret_mingb.setDecimals(1)
    self._ret_mingb.setValue(get_gui_float_default("audit_log.retention_min_free_gb"))
    self._ret_mingb.setSuffix(" GB")
    self._ret_mingb.setToolTip("磁盘剩余空间低于此值时，从最旧录像开始删除")

    self._ret_interval = QDoubleSpinBox()
    self._ret_interval.setRange(0.1, 168.0)
    self._ret_interval.setDecimals(1)
    self._ret_interval.setValue(get_gui_float_default("audit_log.retention_check_interval_h"))
    self._ret_interval.setSuffix(" 小时")

    policy_form.addRow("最大保留天数:", self._ret_maxdays)
    policy_form.addRow("安全磁盘阈值:", self._ret_mingb)
    policy_form.addRow("巡检间隔:", self._ret_interval)

    self._ret_save_btn = QPushButton("💾 保存策略配置")
    self._ret_save_btn.setStyleSheet(self._btn_style(_CYAN))
    self._ret_save_btn.clicked.connect(self._on_retention_save)
    policy_form.addRow("", self._ret_save_btn)
    lay.addWidget(policy_box)

    action_row = QHBoxLayout()
    self._ret_run_btn = QPushButton("🗑 立即执行清理")
    self._ret_run_btn.setStyleSheet(self._btn_style(_RED))
    self._ret_run_btn.clicked.connect(self._on_retention_run_now)
    action_row.addWidget(self._ret_run_btn)
    action_row.addStretch()
    lay.addLayout(action_row)

    self._ret_log = QLabel("尚未执行巡检，点击「立即执行清理」可手动触发一次。")
    self._ret_log.setWordWrap(True)
    self._ret_log.setStyleSheet(
        f"color:{_TEXT_DIM}; font-size:11px; border:1px solid {_BORDER};"
        f" border-radius:6px; padding:8px; background:{_SURFACE};"
    )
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
    except Exception:
        pass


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
    except Exception:
        pass


def install_audit_log_page_sections(page_cls) -> None:
    page_cls._setup_ui = _setup_ui
    page_cls._input_style = _input_style
    page_cls._btn_style = _btn_style
    page_cls._build_storage_tab = _build_storage_tab
    page_cls._load_retention_cfg = _load_retention_cfg
    page_cls._on_retention_save = _on_retention_save
    page_cls._on_retention_run_now = _on_retention_run_now
    page_cls._on_retention_done = _on_retention_done
    page_cls._refresh_storage_panel = _refresh_storage_panel


__all__ = [
    "_RetentionRunThread",
    "_build_storage_tab",
    "_btn_style",
    "_input_style",
    "_load_retention_cfg",
    "_on_retention_done",
    "_on_retention_run_now",
    "_on_retention_save",
    "_refresh_storage_panel",
    "_setup_ui",
    "install_audit_log_page_sections",
]
