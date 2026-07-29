#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Metadata editor and detail panel helpers for the model library page."""
from __future__ import annotations

from yolov8.gui.widgets.model_library_page_state_common import (
    UnifiedModelRecord,
    build_model_detail,
    build_model_detail_html,
    format_tags_for_edit,
)


class ModelLibraryStateDetailMixin:
    """Metadata editor and detail panel helpers for the model library page."""

    def _set_metadata_editor_enabled(self, enabled: bool) -> None:
        for widget_name in ("_task_type_edit_combo", "_tags_edit", "_note_edit", "_save_meta_btn"):
            widget = getattr(self, widget_name, None)
            if widget is not None:
                widget.setEnabled(enabled)

    def _populate_metadata_editors(self, record: UnifiedModelRecord | None) -> None:
        if record is None:
            self._set_metadata_editor_enabled(False)
            if hasattr(self, "_task_type_edit_combo"):
                self._task_type_edit_combo.setCurrentIndex(0)
            if hasattr(self, "_tags_edit"):
                self._tags_edit.clear()
            if hasattr(self, "_note_edit"):
                self._note_edit.clear()
            return

        self._set_metadata_editor_enabled(True)
        if hasattr(self, "_task_type_edit_combo"):
            index = self._task_type_edit_combo.findData(record.task_type)
            self._task_type_edit_combo.setCurrentIndex(index if index >= 0 else 0)
        if hasattr(self, "_tags_edit"):
            self._tags_edit.setText(format_tags_for_edit(record.tags))
        if hasattr(self, "_note_edit"):
            self._note_edit.setPlainText(record.note)

    def _update_detail_panel(self) -> None:
        record = self._selected_model()
        if record is None:
            if hasattr(self, "_ab_table"):
                self._ab_table.setRowCount(0)
            self._detail_text.setPlainText(
                "请选择左侧模型查看详情。\n\n"
                "建议流程：\n"
                "1. 训练完成后自动归档到统一模型目录。\n"
                "2. 在这里设为推理默认、训练默认或发起 A/B 灰度试验。\n"
                "3. 给模型补充任务类型、标签与备注，方便后续筛选。\n"
                "4. 决定上线前，先查看最近一次验证、灰度实验与发布状态。"
            )
            self._populate_metadata_editors(None)
            return
        self._refresh_ab_table()
        latest_experiment = self._selected_ab_experiment() or (self._ab_experiments[0] if self._ab_experiments else None)
        keyword = self._keyword_edit.text().strip()
        if keyword:
            detail_text = build_model_detail_html(record, keyword=keyword)
        else:
            detail_text = build_model_detail(record)
        if latest_experiment is not None:
            experiment_lines = [
                "",
                "模型 A/B 灰度实验",
                f"基线模型: {latest_experiment.baseline_model_name}",
                f"候选模型: {latest_experiment.candidate_model_name}",
                f"试验范围: {' / '.join([item for item in [latest_experiment.site_name, latest_experiment.camera_name] if item]) or '全局'}",
                f"候选流量: {latest_experiment.traffic_ratio}%",
                f"推荐结论: {latest_experiment.recommendation}",
                f"实验摘要: {latest_experiment.summary}",
                f"线上状态: {getattr(latest_experiment, 'runtime_status', '待采集线上指标')}",
                f"止损结论: {getattr(latest_experiment, 'stop_loss_reason', '') or ('已触发' if getattr(latest_experiment, 'stop_loss_triggered', False) else '未触发')}",
                f"转正状态: {'已转正式发布' if getattr(latest_experiment, 'promoted_release_id', '') else ('可转正式发布' if getattr(latest_experiment, 'promote_ready', False) else '待评估')}",
            ]
            if keyword:
                detail_text += "<br><br>" + "<br>".join(experiment_lines)
            else:
                detail_text += "\n" + "\n".join(experiment_lines)
        if keyword:
            self._detail_text.setHtml(detail_text)
        else:
            self._detail_text.setPlainText(detail_text)
        self._populate_metadata_editors(record)


__all__ = ["ModelLibraryStateDetailMixin"]
