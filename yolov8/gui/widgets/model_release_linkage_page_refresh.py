#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Refresh and rendering helpers for ModelReleaseLinkagePage."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path

from PySide6.QtGui import QColor
from PySide6.QtWidgets import QTableWidgetItem

from yolov8.gui.widgets.model_release_linkage_page_common import page_attr as _page_attr
from yolov8.gui.widgets.ui_components import batch_table_update


def _refresh_tables(self) -> None:
    self._updating_tables = True
    try:
        tables = (
            self._ab_table,
            self._release_table,
            self._observation_table,
            self._approval_table,
        )
        with ExitStack() as stack:
            for table in tables:
                stack.enter_context(
                    batch_table_update(table, block_signals=True)
                )

            ab_records = self._filtered_ab_experiments()
            self._ab_table.setRowCount(len(ab_records))
            for row, record in enumerate(ab_records):
                scope = " / ".join(
                    [
                        item
                        for item in [
                            getattr(record, "site_name", ""),
                            getattr(record, "camera_name", ""),
                        ]
                        if item
                    ]
                ) or "全局"
                values = [
                    getattr(record, "created_at", "-"),
                    getattr(record, "baseline_model_name", "-"),
                    getattr(record, "candidate_model_name", "-"),
                    f"{scope} / {getattr(record, 'traffic_ratio', 0)}%",
                    str(
                        getattr(record, "runtime_status", "")
                        or "待采集线上指标"
                    ),
                    (
                        "已转正式"
                        if getattr(record, "promoted_release_id", "")
                        else (
                            "可转正式"
                            if getattr(record, "promote_ready", False)
                            else "待评估"
                        )
                    ),
                ]
                for col, value in enumerate(values):
                    item = QTableWidgetItem(str(value))
                    if col == 0:
                        item.setData(
                            0x0100,
                            str(
                                getattr(record, "experiment_id", "")
                                or ""
                            ),
                        )
                    self._ab_table.setItem(row, col, item)
            self._select_first_row_if_needed(self._ab_table)

            release_records = self._filtered_release_records()
            self._release_table.setRowCount(len(release_records))
            for row, record in enumerate(release_records):
                values = [
                    getattr(record, "released_at", "-"),
                    Path(
                        str(getattr(record, "model_path", "") or "")
                    ).name
                    or "-",
                    getattr(record, "stage", "-"),
                    (
                        getattr(record, "approved_by", "")
                        or getattr(record, "approval_status", "")
                        or "-"
                    ),
                    (
                        "已回滚"
                        if getattr(record, "rolled_back", False)
                        else "观察中"
                    ),
                    getattr(record, "note", "") or "-",
                ]
                for col, value in enumerate(values):
                    item = QTableWidgetItem(str(value))
                    if col == 0:
                        item.setData(
                            0x0100,
                            str(getattr(record, "release_id", "") or ""),
                        )
                    self._release_table.setItem(row, col, item)
            self._select_first_row_if_needed(self._release_table)

            observation_records = self._filtered_observations()
            self._observation_table.setRowCount(len(observation_records))
            for row, record in enumerate(observation_records):
                values = [
                    getattr(record, "window_label", "-"),
                    getattr(record, "status", "-"),
                    getattr(record, "verdict", "") or "-",
                    (
                        f"{float(getattr(record, 'after_fps', 0.0) or 0.0):.2f}/"
                        f"{float(getattr(record, 'before_fps', 0.0) or 0.0):.2f}"
                    ),
                    (
                        f"{int(getattr(record, 'after_alerts', 0) or 0)}/"
                        f"{int(getattr(record, 'before_alerts', 0) or 0)}"
                    ),
                    getattr(record, "rollback_status", "") or "-",
                ]
                for col, value in enumerate(values):
                    self._observation_table.setItem(
                        row,
                        col,
                        QTableWidgetItem(str(value)),
                    )
            self._select_first_row_if_needed(self._observation_table)

            approval_records = self._filtered_approval_records()
            self._approval_table.setRowCount(len(approval_records))
            for row, record in enumerate(approval_records):
                approver_text = (
                    "、".join(
                        list(
                            getattr(record, "current_approvers", [])
                            or []
                        )
                    )
                    or "-"
                )
                values = [
                    getattr(record, "created_at", "-"),
                    getattr(record, "status", "-"),
                    Path(
                        str(
                            getattr(record, "source_model_path", "")
                            or ""
                        )
                    ).name
                    or "-",
                    Path(
                        str(
                            getattr(record, "rollback_target_model", "")
                            or ""
                        )
                    ).name
                    or "-",
                    getattr(record, "risk_verdict", "") or "-",
                    approver_text,
                ]
                for col, value in enumerate(values):
                    item = QTableWidgetItem(str(value))
                    if col == 0:
                        item.setData(
                            0x0100,
                            str(getattr(record, "approval_id", "") or ""),
                        )
                    self._approval_table.setItem(row, col, item)
            self._select_first_row_if_needed(self._approval_table)
    finally:
        self._updating_tables = False

def _on_filter_changed(self, _index: int = 0) -> None:
    self._refresh_tables()
    self._refresh_detail()

def _on_table_selection_changed(self) -> None:
    if self._updating_tables:
        return
    self._refresh_detail()

def _on_release_selection_changed(self) -> None:
    if self._updating_tables:
        return
    self._updating_tables = True
    try:
        with ExitStack() as stack:
            for table in (
                self._observation_table,
                self._approval_table,
            ):
                stack.enter_context(
                    batch_table_update(table, block_signals=True)
                )

            observation_records = self._filtered_observations()
            self._observation_table.setRowCount(len(observation_records))
            for row, record in enumerate(observation_records):
                values = [
                    getattr(record, "window_label", "-"),
                    getattr(record, "status", "-"),
                    getattr(record, "verdict", "") or "-",
                    (
                        f"{float(getattr(record, 'after_fps', 0.0) or 0.0):.2f}/"
                        f"{float(getattr(record, 'before_fps', 0.0) or 0.0):.2f}"
                    ),
                    (
                        f"{int(getattr(record, 'after_alerts', 0) or 0)}/"
                        f"{int(getattr(record, 'before_alerts', 0) or 0)}"
                    ),
                    getattr(record, "rollback_status", "") or "-",
                ]
                for col, value in enumerate(values):
                    self._observation_table.setItem(
                        row,
                        col,
                        QTableWidgetItem(str(value)),
                    )
            self._select_first_row_if_needed(self._observation_table)

            approval_records = self._filtered_approval_records()
            self._approval_table.setRowCount(len(approval_records))
            for row, record in enumerate(approval_records):
                approver_text = (
                    "、".join(
                        list(
                            getattr(record, "current_approvers", [])
                            or []
                        )
                    )
                    or "-"
                )
                values = [
                    getattr(record, "created_at", "-"),
                    getattr(record, "status", "-"),
                    Path(
                        str(
                            getattr(record, "source_model_path", "")
                            or ""
                        )
                    ).name
                    or "-",
                    Path(
                        str(
                            getattr(record, "rollback_target_model", "")
                            or ""
                        )
                    ).name
                    or "-",
                    getattr(record, "risk_verdict", "") or "-",
                    approver_text,
                ]
                for col, value in enumerate(values):
                    item = QTableWidgetItem(str(value))
                    if col == 0:
                        item.setData(
                            0x0100,
                            str(getattr(record, "approval_id", "") or ""),
                        )
                    self._approval_table.setItem(row, col, item)
            self._select_first_row_if_needed(self._approval_table)
    finally:
        self._updating_tables = False
    self._refresh_detail()

def _refresh_support_panel(self) -> None:
    profiles = _page_attr("build_yolo_support_matrix")(config=self._config)
    capability_names = [
        "train",
        "validate",
        "predict",
        "track",
        "export",
        "report",
        "leaderboard",
        "ab_test",
        "release",
    ]
    with batch_table_update(self._support_table):
        self._support_table.setRowCount(len(profiles))
        for row, profile in enumerate(profiles):
            values = [profile.version, profile.task_label]
            values.extend(
                "支持" if profile.capability_enabled(name) else "灰置"
                for name in capability_names
            )
            primary_reason = ""
            for name in capability_names:
                if not profile.capability_enabled(name):
                    primary_reason = profile.capability_reason(name)
                    if primary_reason:
                        break
            if not primary_reason and profile.notes:
                primary_reason = profile.notes[0]
            values.append(primary_reason)
            for col, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                if 2 <= col <= 10:
                    enabled = value == "支持"
                    item.setForeground(
                        QColor("#10B981" if enabled else "#F59E0B")
                    )
                self._support_table.setItem(row, col, item)

    enabled_count = sum(
        1
        for profile in profiles
        for name in capability_names
        if profile.capability_enabled(name)
    )
    total_count = len(profiles) * len(capability_names)
    self._support_summary_lbl.setText(
        f"当前发布工作流已关联 {len(profiles)} 个家族/任务条目，已开放能力 {enabled_count}/{total_count}。"
    )

def _refresh_detail(self) -> None:
    model = self._selected_model_record()
    selected_ab = self._selected_ab_experiment()
    selected_release = self._effective_release()
    selected_approval = self._selected_approval()
    latest_review = self._all_reviews[0] if self._all_reviews else None

    lines = ["模型发布联动详情", ""]
    lines.append(f"- 当前模型：{model.name if model is not None else '全部模型'}")
    lines.append(f"- 数据集：{self._dataset_edit.text().strip() or '未指定'}")
    lines.append(f"- 站点 / 摄像头：{self._site_edit.text().strip() or '全局'} / {self._camera_edit.text().strip() or '全部'}")
    if self._recommendation is not None:
        lines.extend(
            [
                "",
                "推荐模型",
                f"- 推荐结果：{getattr(getattr(self._recommendation, 'record', None), 'name', '') or '暂无'}",
                *[f"- {item}" for item in list(getattr(self._recommendation, "reasons", []) or [])[:4]],
            ]
        )
    if selected_ab is not None:
        lines.extend(
            [
                "",
                "A/B 灰度实验",
                f"- 候选模型：{getattr(selected_ab, 'candidate_model_name', '-')}",
                f"- 线上状态：{getattr(selected_ab, 'runtime_status', '-')}",
                f"- 止损结论：{getattr(selected_ab, 'stop_loss_reason', '') or ('已触发' if getattr(selected_ab, 'stop_loss_triggered', False) else '未触发')}",
                f"- 转正状态：{'已转正式发布' if getattr(selected_ab, 'promoted_release_id', '') else ('可转正式发布' if getattr(selected_ab, 'promote_ready', False) else '待评估')}",
            ]
        )
    if selected_release is not None:
        lines.extend(
            [
                "",
                "灰度发布",
                f"- 发布模型：{getattr(selected_release, 'model_path', '-')}",
                f"- 发布阶段：{getattr(selected_release, 'stage', '-')}",
                f"- 审批人：{getattr(selected_release, 'approved_by', '') or getattr(selected_release, 'approval_status', '') or '-'}",
                f"- 回滚状态：{'已回滚' if getattr(selected_release, 'rolled_back', False) else '观察中'}",
            ]
        )
    if selected_approval is not None:
        lines.extend(
            [
                "",
                "回滚审批",
                f"- 风险结论：{getattr(selected_approval, 'risk_verdict', '') or '-'}",
                f"- 审批状态：{getattr(selected_approval, 'status', '-')}",
                f"- 回滚目标：{getattr(selected_approval, 'rollback_target_model', '') or '-'}",
            ]
        )
    if latest_review is not None:
        lines.extend(
            [
                "",
                "最新效果复盘",
                f"- 结论：{getattr(latest_review, 'verdict', '-')}",
                f"- 保留建议：{getattr(latest_review, 'keep_recommendation', '-')}",
                f"- FPS 变化：{float(getattr(latest_review, 'fps_delta', 0.0) or 0.0):+.2f}",
                f"- 告警变化：{int(getattr(latest_review, 'alert_delta', 0) or 0):+d}",
                f"- 风险评分：{float(getattr(latest_review, 'risk_score', 0.0) or 0.0):.1f}",
            ]
        )
    self._detail_text.setPlainText("\n".join(lines))
    self._refresh_action_buttons()

def _refresh_action_buttons(self) -> None:
    record = self._selected_model_record()
    record_profile = self._profile_for_record(record)
    release_ready = bool(record_profile and record_profile.capability_enabled("release"))
    release_reason = "" if release_ready else (record_profile.capability_reason("release") if record_profile is not None else "当前未选中模型。")
    if hasattr(self, "_publish_selected_btn"):
        self._publish_selected_btn.setEnabled(record is not None and release_ready)
        self._publish_selected_btn.setToolTip("" if self._publish_selected_btn.isEnabled() else release_reason)

    selected_ab = self._selected_ab_experiment()
    candidate_profile = self._profile_for_model_path(getattr(selected_ab, "candidate_model_path", "") if selected_ab is not None else "")
    ab_predict_ready = bool(candidate_profile and candidate_profile.capability_enabled("predict"))
    ab_predict_reason = "" if ab_predict_ready else (candidate_profile.capability_reason("predict") if candidate_profile is not None else "当前未选中 A/B 实验。")
    if hasattr(self, "_evaluate_selected_ab_btn"):
        self._evaluate_selected_ab_btn.setEnabled(selected_ab is not None and ab_predict_ready)
        self._evaluate_selected_ab_btn.setToolTip("" if self._evaluate_selected_ab_btn.isEnabled() else ab_predict_reason)

    ab_release_ready = bool(candidate_profile and candidate_profile.capability_enabled("release"))
    ab_release_reason = "" if ab_release_ready else (candidate_profile.capability_reason("release") if candidate_profile is not None else "当前未选中 A/B 实验。")
    if hasattr(self, "_promote_selected_ab_btn"):
        self._promote_selected_ab_btn.setEnabled(
            selected_ab is not None
            and not bool(getattr(selected_ab, "promoted_release_id", ""))
            and ab_release_ready
        )
        self._promote_selected_ab_btn.setToolTip("" if self._promote_selected_ab_btn.isEnabled() else ab_release_reason)

def _refresh_page(self) -> None:
    self._all_models = _page_attr("list_unified_models")(self._config, project_root=self._project_root)
    self._all_ab_experiments = list(_page_attr("list_model_ab_experiments")(project_root=self._project_root, limit=100))
    self._all_release_records = list(_page_attr("list_model_release_records")(project_root=self._project_root))
    self._all_observations = list(_page_attr("list_model_release_observations")(project_root=self._project_root, limit=100))
    self._all_approvals = list(_page_attr("list_model_rollback_approvals")(project_root=self._project_root, limit=100))
    self._all_reviews = list(_page_attr("list_model_release_effect_review_v2_reports")(project_root=self._project_root, limit=20))
    self._refresh_support_panel()
    self._refresh_model_combo()
    if not self._dataset_edit.text().strip():
        self._dataset_edit.setText(str(self._config.get("paths.data_config", "") or ""))
    self._refresh_tables()
    self._refresh_detail()
    release_count = len(self._all_release_records)
    ab_count = len(self._all_ab_experiments)
    approval_count = len([item for item in self._all_approvals if str(getattr(item, "status", "") or "") in {"待审批", "待二审"}])
    self._summary_lbl.setText(
        f"当前累计 A/B 实验 {ab_count} 条，发布记录 {release_count} 条，待处理回滚审批 {approval_count} 条。"
    )
    self._status_lbl.setText("模型发布联动页已刷新。")


_REFRESH_METHODS = ('_refresh_tables', '_on_filter_changed', '_on_table_selection_changed', '_on_release_selection_changed', '_refresh_support_panel', '_refresh_detail', '_refresh_action_buttons', '_refresh_page')


def install_model_release_linkage_page_refresh(page_cls) -> None:
    for name in _REFRESH_METHODS:
        setattr(page_cls, name, globals()[name])


__all__ = ["install_model_release_linkage_page_refresh"]
