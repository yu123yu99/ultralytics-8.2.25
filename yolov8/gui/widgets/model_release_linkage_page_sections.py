#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""UI sections for ModelReleaseLinkagePage."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTextEdit,
    QVBoxLayout,
)

from yolov8.gui.widgets.responsive_layout import ResponsiveFlowLayout

def _build_ui(self) -> None:
    root = QVBoxLayout(self)
    root.setContentsMargins(14, 14, 14, 14)
    root.setSpacing(10)

    title_box = QVBoxLayout()
    title = QLabel("模型发布联动页")
    title.setObjectName("PageTitle")
    title_box.addWidget(title)
    subtitle = QLabel("把推荐模型、A/B 灰度结果、灰度发布、上线观察和回滚审批放到一条完整上线链路里。")
    subtitle.setObjectName("MutedText")
    subtitle.setWordWrap(True)
    title_box.addWidget(subtitle)
    root.addLayout(title_box)
    actions = ResponsiveFlowLayout(horizontal_spacing=8, vertical_spacing=8)
    for text, callback, primary in (
        ("刷新联动", self._refresh_page, True),
        ("生成推荐", self._on_generate_recommendation, False),
        ("灰度发布选中模型", self._on_publish_selected_model, False),
        ("执行上线观察", self._on_evaluate_observations, False),
        ("评估选中 A/B", self._on_evaluate_selected_ab, False),
        ("A/B 转正式", self._on_promote_selected_ab, False),
        ("通过回滚审批", self._on_approve_selected_rollback, False),
        ("驳回回滚审批", self._on_reject_selected_rollback, False),
    ):
        btn = QPushButton(text)
        btn.setObjectName("BtnPrimary" if primary else "BtnSecondary")
        btn.clicked.connect(callback)
        if callback == self._on_publish_selected_model:
            self._publish_selected_btn = btn
        elif callback == self._on_evaluate_selected_ab:
            self._evaluate_selected_ab_btn = btn
        elif callback == self._on_promote_selected_ab:
            self._promote_selected_ab_btn = btn
        actions.addWidget(btn)
    root.addLayout(actions)

    filter_card = QFrame()
    filter_card.setObjectName("Card")
    filter_layout = QGridLayout(filter_card)
    filter_layout.setContentsMargins(10, 10, 10, 10)
    filter_layout.setHorizontalSpacing(8)
    filter_layout.setVerticalSpacing(8)

    filter_layout.addWidget(QLabel("候选模型"), 0, 0)
    self._model_combo = QComboBox()
    self._model_combo.currentIndexChanged.connect(self._on_filter_changed)
    filter_layout.addWidget(self._model_combo, 0, 1)
    filter_layout.addWidget(QLabel("数据集"), 0, 2)
    self._dataset_edit = QLineEdit()
    self._dataset_edit.setPlaceholderText("例如：data/factory.yaml")
    filter_layout.addWidget(self._dataset_edit, 0, 3)
    filter_layout.addWidget(QLabel("站点"), 1, 0)
    self._site_edit = QLineEdit()
    self._site_edit.setPlaceholderText("例如：一号站点")
    filter_layout.addWidget(self._site_edit, 1, 1)
    filter_layout.addWidget(QLabel("摄像头"), 1, 2)
    self._camera_edit = QLineEdit()
    self._camera_edit.setPlaceholderText("例如：cam_01")
    filter_layout.addWidget(self._camera_edit, 1, 3)
    filter_layout.addWidget(QLabel("审批人"), 2, 0)
    self._approver_edit = QLineEdit()
    self._approver_edit.setPlaceholderText("发布或审批时必填")
    filter_layout.addWidget(self._approver_edit, 2, 1)
    filter_layout.addWidget(QLabel("备注"), 2, 2)
    self._note_edit = QLineEdit()
    self._note_edit.setPlaceholderText("例如：夜班灰度 / 达标转正式 / 回滚审批")
    filter_layout.addWidget(self._note_edit, 2, 3)
    root.addWidget(filter_card)

    self._summary_lbl = QLabel("等待刷新模型发布联动页。")
    self._summary_lbl.setObjectName("SectionTitle")
    root.addWidget(self._summary_lbl)

    support_card = QFrame()
    support_card.setObjectName("Card")
    support_layout = QVBoxLayout(support_card)
    support_layout.setContentsMargins(10, 10, 10, 10)
    support_layout.setSpacing(8)

    support_header = QHBoxLayout()
    support_title = QLabel("YOLO 支持矩阵")
    support_title.setObjectName("SectionTitle")
    support_header.addWidget(support_title)
    support_header.addStretch()
    self._support_refresh_btn = QPushButton("刷新支持矩阵")
    self._support_refresh_btn.setObjectName("BtnSecondary")
    self._support_refresh_btn.clicked.connect(self._refresh_support_panel)
    support_header.addWidget(self._support_refresh_btn)
    support_layout.addLayout(support_header)

    self._support_summary_lbl = QLabel("正在加载发布链路支持情况...")
    self._support_summary_lbl.setObjectName("MutedText")
    support_layout.addWidget(self._support_summary_lbl)

    self._support_table = QTableWidget(0, 12)
    self._support_table.setObjectName("DataTable")
    self._support_table.setHorizontalHeaderLabels(
        ["家族", "任务", "训练", "验证", "推理", "跟踪", "导出", "报告", "排行", "A/B", "发布", "说明"]
    )
    self._support_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    self._support_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    self._support_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    self._support_table.verticalHeader().setVisible(False)
    self._support_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
    self._support_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
    for column in range(2, 11):
        self._support_table.horizontalHeader().setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
    self._support_table.horizontalHeader().setSectionResizeMode(11, QHeaderView.ResizeMode.Stretch)
    support_layout.addWidget(self._support_table)
    root.addWidget(support_card)

    tables = QGridLayout()
    tables.setHorizontalSpacing(10)
    tables.setVerticalSpacing(10)

    self._ab_table = self._build_table(["时间", "基线模型", "候选模型", "范围", "线上状态", "转正"])
    self._release_table = self._build_table(["发布时间", "模型", "阶段", "审批", "回滚", "备注"])
    self._observation_table = self._build_table(["窗口", "状态", "结论", "FPS", "告警", "回滚建议"])
    self._approval_table = self._build_table(["时间", "状态", "源模型", "回滚目标", "风险结论", "审批人"])

    self._ab_table.itemSelectionChanged.connect(self._on_table_selection_changed)
    self._release_table.itemSelectionChanged.connect(self._on_release_selection_changed)
    self._observation_table.itemSelectionChanged.connect(self._on_table_selection_changed)
    self._approval_table.itemSelectionChanged.connect(self._on_table_selection_changed)

    tables.addWidget(self._wrap_table("A/B 灰度实验", self._ab_table), 0, 0)
    tables.addWidget(self._wrap_table("发布记录", self._release_table), 0, 1)
    tables.addWidget(self._wrap_table("上线观察", self._observation_table), 1, 0)
    tables.addWidget(self._wrap_table("回滚审批", self._approval_table), 1, 1)
    root.addLayout(tables, 1)

    self._detail_text = QTextEdit()
    self._detail_text.setObjectName("CodeDisplay")
    self._detail_text.setReadOnly(True)
    root.addWidget(self._detail_text, 1)

    self._status_lbl = QLabel("等待模型发布联动动作。")
    self._status_lbl.setObjectName("MutedText")
    root.addWidget(self._status_lbl)

def _build_table(headers: list[str]) -> QTableWidget:
    table = QTableWidget(0, len(headers))
    table.setObjectName("DataTable")
    table.setHorizontalHeaderLabels(headers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setAlternatingRowColors(True)
    table.verticalHeader().setVisible(False)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    return table

def _wrap_table(title: str, table: QTableWidget) -> QFrame:
    frame = QFrame()
    frame.setObjectName("Card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(10, 10, 10, 10)
    layout.setSpacing(6)
    label = QLabel(title)
    label.setObjectName("SectionTitle")
    layout.addWidget(label)
    layout.addWidget(table)
    return frame


def install_model_release_linkage_page_sections(page_cls) -> None:
    page_cls._build_ui = _build_ui
    page_cls._build_table = staticmethod(_build_table)
    page_cls._wrap_table = staticmethod(_wrap_table)


__all__ = ["install_model_release_linkage_page_sections"]
