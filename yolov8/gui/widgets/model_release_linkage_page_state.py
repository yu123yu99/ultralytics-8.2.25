#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Selection and filtering helpers for ModelReleaseLinkagePage."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QTableWidget

from yolov8.gui.widgets.model_library_page_helpers import UnifiedModelRecord
from yolov8.gui.widgets.model_release_linkage_page_common import page_attr as _page_attr


def apply_navigation_context(self, context: dict | None) -> None:
    self._navigation_context = dict(context or {})
    model_path = str(self._navigation_context.get("model_path", "") or self._navigation_context.get("preferred_path", "") or "")
    if model_path:
        index = self._model_combo.findData(model_path)
        if index >= 0:
            self._model_combo.setCurrentIndex(index)
    if self._navigation_context.get("site_name"):
        self._site_edit.setText(str(self._navigation_context.get("site_name") or ""))
    if self._navigation_context.get("camera_name"):
        self._camera_edit.setText(str(self._navigation_context.get("camera_name") or ""))
    self._refresh_tables()
    self._refresh_detail()

def _selected_model_record(self) -> UnifiedModelRecord | None:
    model_path = str(self._model_combo.currentData() or "").strip()
    return next((item for item in self._all_models if item.relative_path == model_path), None)

def _profile_for_model_path(self, model_path: str | Path | None):
    path_text = str(model_path or "").strip()
    if not path_text:
        return None
    try:
        return _page_attr("build_model_profile")(path_text, config=self._config)
    except Exception:
        return None

def _profile_for_record(self, record: UnifiedModelRecord | None):
    if record is None:
        return None
    return self._profile_for_model_path(record.relative_path)

def _selected_ab_experiment(self):
    row = self._ab_table.currentRow()
    rows = self._filtered_ab_experiments()
    if row < 0 or row >= len(rows):
        return None
    return rows[row]

def _selected_release(self):
    row = self._release_table.currentRow()
    rows = self._filtered_release_records()
    if row < 0 or row >= len(rows):
        return None
    return rows[row]

def _selected_approval(self):
    row = self._approval_table.currentRow()
    rows = self._filtered_approval_records()
    if row < 0 or row >= len(rows):
        return None
    return rows[row]

def _effective_release(self):
    selected = self._selected_release()
    if selected is not None:
        return selected
    records = self._filtered_release_records()
    return records[0] if records else None

def _filter_text(value: str, keyword: str) -> bool:
    return not keyword or keyword in str(value or "")

def _filtered_ab_experiments(self):
    model = self._selected_model_record()
    site_name = self._site_edit.text().strip()
    camera_name = self._camera_edit.text().strip()
    records = list(self._all_ab_experiments)
    if model is not None:
        records = [
            item
            for item in records
            if model.relative_path in {str(getattr(item, "baseline_model_path", "") or ""), str(getattr(item, "candidate_model_path", "") or "")}
        ]
    if site_name:
        records = [item for item in records if self._filter_text(getattr(item, "site_name", ""), site_name)]
    if camera_name:
        records = [item for item in records if self._filter_text(getattr(item, "camera_name", ""), camera_name)]
    return records

def _filtered_release_records(self):
    model = self._selected_model_record()
    records = list(self._all_release_records)
    if model is not None:
        records = [item for item in records if str(getattr(item, "model_path", "") or "") == model.relative_path]
    return records

def _filtered_observations(self):
    selected_release = self._effective_release()
    records = list(self._all_observations)
    if selected_release is not None:
        records = [item for item in records if str(getattr(item, "release_id", "") or "") == str(getattr(selected_release, "release_id", "") or "")]
    return records

def _filtered_approval_records(self):
    selected_release = self._effective_release()
    records = list(self._all_approvals)
    if selected_release is not None:
        records = [item for item in records if str(getattr(item, "release_id", "") or "") == str(getattr(selected_release, "release_id", "") or "")]
    return records

def _refresh_model_combo(self) -> None:
    current = str(self._model_combo.currentData() or "").strip()
    self._model_combo.blockSignals(True)
    try:
        self._model_combo.clear()
        self._model_combo.addItem("全部模型", "")
        for record in self._all_models:
            self._model_combo.addItem(record.name, record.relative_path)
        index = self._model_combo.findData(current)
        self._model_combo.setCurrentIndex(index if index >= 0 else 0)
    finally:
        self._model_combo.blockSignals(False)

def _select_first_row_if_needed(self, table: QTableWidget) -> None:
    if table.rowCount() > 0 and table.currentRow() < 0:
        table.selectRow(0)


_STATE_METHODS = ('apply_navigation_context', '_selected_model_record', '_profile_for_model_path', '_profile_for_record', '_selected_ab_experiment', '_selected_release', '_selected_approval', '_effective_release', '_filtered_ab_experiments', '_filtered_release_records', '_filtered_observations', '_filtered_approval_records', '_refresh_model_combo', '_select_first_row_if_needed')


def install_model_release_linkage_page_state(page_cls) -> None:
    for name in _STATE_METHODS:
        setattr(page_cls, name, globals()[name])
    page_cls._filter_text = staticmethod(_filter_text)


__all__ = ["install_model_release_linkage_page_state"]
