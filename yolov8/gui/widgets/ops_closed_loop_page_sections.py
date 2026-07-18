#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""UI construction for OpsClosedLoopPage."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from yolov8.gui.widgets.yolo_support_panel import create_yolo_support_panel


class _OpsSummaryCard(QFrame):
    """运维闭环概览卡。"""

    def __init__(self, title: str, color: str, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("GuardCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(6)

        title_label = QLabel(title)
        title_label.setObjectName("MutedText")
        layout.addWidget(title_label)

        self.value_label = QLabel("--")
        self.value_label.setStyleSheet(f"color:{color}; font-size:22px; font-weight:800;")
        layout.addWidget(self.value_label)

        self.detail_label = QLabel("")
        self.detail_label.setWordWrap(True)
        self.detail_label.setStyleSheet("color:#6B7280; font-size:10px;")
        layout.addWidget(self.detail_label)

    def set_value(self, value: str, detail: str = "") -> None:
        self.value_label.setText(value)
        self.detail_label.setText(detail)

def _build_ui(self) -> None:
    root = QVBoxLayout(self)
    root.setContentsMargins(16, 16, 16, 16)
    root.setSpacing(12)

    header = QHBoxLayout()
    title_box = QVBoxLayout()
    title = QLabel("运维闭环中心")
    title.setObjectName("GuardTitle")
    title_box.addWidget(title)
    subtitle = QLabel("把运行守护告警、模型发布、数据集版本、现场巡检、日志异常和离线诊断包统一留档。")
    subtitle.setObjectName("MutedText")
    title_box.addWidget(subtitle)
    header.addLayout(title_box, 1)

    self._template_combo = QComboBox()
    self._template_combo.addItem("交付前检查清单", "delivery")
    self._template_combo.addItem("换模型前检查清单", "model_switch")
    self._template_combo.addItem("启用摄像头前检查清单", "camera_enable")
    self._template_combo.addItem("恢复备份前检查清单", "backup_restore")
    self._template_combo.setMinimumWidth(168)
    header.addWidget(self._template_combo)

    self._timeline_filter_combo = QComboBox()
    for label in (
        "全部",
        "运行守护",
        "模型发布",
        "发布风险",
        "上线观察",
        "回滚审批",
        "数据版本",
        "告警工单",
        "日志异常",
        "诊断包",
        "加密诊断包",
        "远程协助",
        "SLA联动",
        "值班日报",
        "冷热分层",
        "三方分析",
        "现场巡检",
        "多站点批量任务",
        "多站点总览",
    ):
        self._timeline_filter_combo.addItem(label, label)
    self._timeline_filter_combo.setMinimumWidth(132)
    self._timeline_filter_combo.currentIndexChanged.connect(self._refresh_records)
    header.addWidget(self._timeline_filter_combo)
    root.addLayout(header)

    actions = [
        ("生成三方关联分析", self._generate_correlation),
        ("执行巡检模板", self._run_template),
        ("日志异常归类", self._classify_logs),
        ("生成离线诊断包", self._create_diagnostic_package),
        ("生成脱敏诊断包", self._create_sanitized_package),
        ("生成访问码诊断包", self._create_encrypted_package),
        ("生成专业加密诊断包", self._create_professional_package),
        ("评估上线观察", self._evaluate_release_observation),
        ("提交回滚审批", self._execute_rollback_approval),
        ("驳回回滚审批", self._reject_rollback_approval),
        ("导出回滚审计", self._export_rollback_audit),
        ("评估发布风险", self._assess_release_risk),
        ("导入远程建议", self._import_remote_advice),
        ("建议映射模板", self._map_remote_advice_to_template),
        ("建议转工单", self._convert_remote_advice_to_tickets),
        ("执行SLA联动", self._run_sla_followups),
        ("执行冷热分层", self._run_storage_tiering),
        ("执行历史清理", self._run_storage_cleanup),
        ("恢复最近归档", self._restore_latest_storage_layer),
        ("刷新多站点总览", self._refresh_multi_site_overview),
        ("生成值班日报", self._generate_duty_report),
        ("打开最近文件", self._open_last_file),
        ("刷新记录", self._refresh_records),
    ]
    action_frame = QFrame()
    action_frame.setObjectName("ActionToolbar")
    action_grid = QGridLayout(action_frame)
    action_grid.setContentsMargins(8, 6, 8, 6)
    action_grid.setHorizontalSpacing(8)
    action_grid.setVerticalSpacing(6)
    for index, (text, callback) in enumerate(actions):
        btn = QPushButton(text)
        btn.setObjectName("BtnPrimary" if text == "生成离线诊断包" else "BtnSecondary")
        btn.setMinimumWidth(118)
        btn.clicked.connect(callback)
        action_grid.addWidget(btn, index // 5, index % 5)
    root.addWidget(action_frame)

    grid = QGridLayout()
    grid.setHorizontalSpacing(10)
    grid.setVerticalSpacing(10)
    self._guard_card = _OpsSummaryCard("运行守护联动", "#F59E0B")
    self._correlation_card = _OpsSummaryCard("三方关联分析", "#38BDF8")
    self._inspection_card = _OpsSummaryCard("现场巡检留档", "#10B981")
    self._log_card = _OpsSummaryCard("日志异常归类", "#A78BFA")
    self._diagnostic_card = _OpsSummaryCard("离线诊断包", "#00E5FF")
    self._protected_card = _OpsSummaryCard("访问码诊断包", "#22D3EE")
    self._storage_card = _OpsSummaryCard("冷热分层", "#67E8F9")
    self._timeline_card = _OpsSummaryCard("闭环时间线", "#F97316")
    self._observation_card = _OpsSummaryCard("上线观察窗口", "#22C55E")
    self._risk_card = _OpsSummaryCard("发布风险评分", "#EF4444")
    self._advice_card = _OpsSummaryCard("远程协助建议", "#F43F5E")
    self._sla_card = _OpsSummaryCard("SLA 超时联动", "#FB7185")
    self._multi_site_card = _OpsSummaryCard("多站点总览", "#FACC15")
    self._duty_card = _OpsSummaryCard("生产值班日报", "#14B8A6")
    for index, card in enumerate(
        [
            self._guard_card,
            self._correlation_card,
            self._inspection_card,
            self._log_card,
            self._diagnostic_card,
            self._protected_card,
            self._storage_card,
            self._timeline_card,
            self._observation_card,
            self._risk_card,
            self._advice_card,
            self._sla_card,
            self._multi_site_card,
            self._duty_card,
        ]
    ):
        grid.addWidget(card, index // 3, index % 3)
    root.addLayout(grid)

    self._record_table = QTableWidget(0, 4)
    self._record_table.setObjectName("DataTable")
    self._record_table.setHorizontalHeaderLabels(["类型", "时间", "状态/结论", "文件/说明"])
    self._record_table.verticalHeader().setVisible(False)
    self._record_table.setAlternatingRowColors(True)
    self._record_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    root.addWidget(self._record_table, 1)

    self._detail_text = QTextEdit()
    self._detail_text.setObjectName("CodeDisplay")
    self._detail_text.setReadOnly(True)
    root.addWidget(self._detail_text, 1)
    root.addWidget(
        create_yolo_support_panel(
            self,
            self._refresh_support_panel,
            title="YOLO 支持矩阵",
            button_text="刷新支持矩阵",
            summary_text="正在读取运维闭环链当前模型的家族与任务能力...",
        )
    )

    self._status_lbl = QLabel("等待生成运维闭环记录。")
    self._status_lbl.setObjectName("MutedText")
    root.addWidget(self._status_lbl)



def install_ops_closed_loop_page_sections(page_cls) -> None:
    page_cls._build_ui = _build_ui


__all__ = ["install_ops_closed_loop_page_sections"]
