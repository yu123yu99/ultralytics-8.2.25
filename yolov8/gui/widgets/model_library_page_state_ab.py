#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A/B experiment table state helpers for the model library page."""
from __future__ import annotations

from yolov8.gui.widgets.ui_components import batch_table_update
from yolov8.gui.widgets.model_library_page_state_common import (
    QTableWidgetItem,
    Qt,
    UnifiedModelRecord,
)


class ModelLibraryStateABMixin:
    """A/B experiment table state helpers for the model library page."""

    def _load_ab_runtime_editors(self, experiment) -> None:
        field_map = {
            "_ab_baseline_fps_spin": float(getattr(experiment, "baseline_online_fps", -1.0) or 0.0) if experiment else 0.0,
            "_ab_candidate_fps_spin": float(getattr(experiment, "candidate_online_fps", -1.0) or 0.0) if experiment else 0.0,
            "_ab_baseline_alert_spin": float(getattr(experiment, "baseline_online_alert_rate", -1.0) or 0.0) if experiment else 0.0,
            "_ab_candidate_alert_spin": float(getattr(experiment, "candidate_online_alert_rate", -1.0) or 0.0) if experiment else 0.0,
            "_ab_baseline_hit_spin": float(getattr(experiment, "baseline_online_hit_rate", -1.0) or 0.0) if experiment else 0.0,
            "_ab_candidate_hit_spin": float(getattr(experiment, "candidate_online_hit_rate", -1.0) or 0.0) if experiment else 0.0,
            "_ab_stop_loss_alert_spin": float(getattr(experiment, "stop_loss_alert_increase_pct", 20.0) or 20.0) if experiment else 20.0,
            "_ab_stop_loss_fps_spin": float(getattr(experiment, "stop_loss_fps_drop_pct", 15.0) or 15.0) if experiment else 15.0,
            "_ab_stop_loss_hit_spin": float(getattr(experiment, "stop_loss_hit_rate_drop_pct", 10.0) or 10.0) if experiment else 10.0,
        }
        for widget_name, value in field_map.items():
            widget = getattr(self, widget_name, None)
            if widget is not None:
                widget.setValue(value)

    def _experiments_for_record(self, record: UnifiedModelRecord | None):
        if record is None:
            return []
        related = [
            item
            for item in self._all_ab_experiments
            if record.relative_path in {str(item.candidate_model_path or ""), str(item.baseline_model_path or "")}
        ]
        return sorted(related, key=lambda item: item.created_at, reverse=True)

    def _refresh_ab_table(self) -> None:
        if not hasattr(self, "_ab_table"):
            return
        selected = self._selected_ab_experiment()
        selected_id = str(getattr(selected, "experiment_id", "") or "")
        record = self._selected_model()
        related = self._experiments_for_record(record)
        self._ab_experiments = related if record is not None else list(self._all_ab_experiments)
        with batch_table_update(self._ab_table, block_signals=True):
            self._ab_table.setRowCount(len(self._ab_experiments))
            for row, experiment in enumerate(self._ab_experiments):
                scope_text = " / ".join([item for item in [experiment.site_name, experiment.camera_name] if item]) or "全局"
                runtime_status_text = getattr(experiment, "runtime_status", "") or ("已采纳" if getattr(experiment, "applied_as_default", False) else "待决策")
                stop_loss_text = getattr(experiment, "stop_loss_reason", "") or ("已触发" if getattr(experiment, "stop_loss_triggered", False) else "未触发")
                promote_text = "已转正式" if getattr(experiment, "promoted_release_id", "") else ("可转正式" if getattr(experiment, "promote_ready", False) else "待评估")
                values = [
                    experiment.created_at,
                    experiment.baseline_model_name,
                    experiment.candidate_model_name,
                    f"{scope_text} / {experiment.traffic_ratio}%",
                    experiment.recommendation,
                    runtime_status_text,
                    stop_loss_text,
                    promote_text,
                    "已采纳" if getattr(experiment, "applied_as_default", False) else "待决策",
                ]
                for col, value in enumerate(values):
                    item = QTableWidgetItem(str(value))
                    if col == 0:
                        item.setData(Qt.ItemDataRole.UserRole, experiment.experiment_id)
                    self._ab_table.setItem(row, col, item)
            if self._ab_experiments:
                selected_row = next(
                    (row for row, experiment in enumerate(self._ab_experiments) if experiment.experiment_id == selected_id),
                    0,
                )
                self._ab_table.selectRow(selected_row)

    def _on_table_selection_changed(self) -> None:
        self._refresh_ab_table()
        self._update_detail_panel()
        self._refresh_actions()

    def _on_ab_selection_changed(self) -> None:
        self._load_ab_runtime_editors(self._selected_ab_experiment())
        self._update_detail_panel()
        self._refresh_actions()


__all__ = ["ModelLibraryStateABMixin"]
