#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Core model library state, filtering, and table helpers."""
from __future__ import annotations

from yolov8.gui.widgets.ui_components import batch_table_update
from yolov8.gui.widgets.model_library_page_state_common import (
    Path,
    QColor,
    QTableWidgetItem,
    ToastNotification,
    UnifiedModelRecord,
    build_model_profile,
    collect_model_tags,
    format_model_size,
    format_model_time,
    format_status_text,
    format_task_label,
    format_validation_count,
    format_validation_score,
    list_model_ab_experiments,
    list_model_release_records,
    list_unified_models,
    logger,
    source_to_color,
    summarize_model_release_status,
    validation_record_primary_metric_value,
)


class ModelLibraryStateCoreMixin:
    """Core model library state, filtering, and table helpers."""

    def _refresh_models(self, show_toast: bool = False, *, preferred_path: str | None = None) -> None:
        self._all_models = self._model_library_callable("list_unified_models", list_unified_models)(self._config, project_root=self._project_root)
        self._all_ab_experiments = list(self._model_library_callable("list_model_ab_experiments", list_model_ab_experiments)(project_root=self._project_root, limit=50))
        self._ab_experiments = list(self._all_ab_experiments)
        self._update_summary()
        self._refresh_support_panel()
        self._refresh_ecosystem_capability_smoke_panel()
        self._refresh_release_status()
        self._refresh_tag_filter_options()
        self._apply_filters(preferred_path=preferred_path)
        self._apply_navigation_context()
        if show_toast:
            ToastNotification.show_message("模型库已刷新", level="OK")

    def apply_navigation_context(self, context: dict | None) -> None:
        self._navigation_context = dict(context or {})
        model_path = str(
            self._navigation_context.get("model_path", "")
            or self._navigation_context.get("preferred_path", "")
            or self._navigation_context.get("reference_path", "")
            or ""
        )
        keyword = str(self._navigation_context.get("source_label", "") or "")
        if keyword and hasattr(self, "_keyword_edit"):
            self._keyword_edit.setText(keyword)
        if model_path:
            self._apply_filters(preferred_path=model_path)
        else:
            self._apply_navigation_context()

    def _apply_navigation_context(self) -> bool:
        context = self._navigation_context
        if not context or not self._visible_models:
            return False
        model_path = str(
            context.get("model_path", "")
            or context.get("preferred_path", "")
            or context.get("reference_path", "")
            or ""
        )
        model_name = Path(model_path).name if model_path else str(context.get("source_label", "") or "")
        best_row = -1
        best_score = 0
        for row_index, record in enumerate(self._visible_models):
            score = 0
            if model_path and model_path in {record.relative_path, str(getattr(record, "absolute_path", ""))}:
                score = max(score, 180)
            if model_name and model_name in record.name:
                score = max(score, 120)
            if score > best_score:
                best_score = score
                best_row = row_index
        if best_row < 0 or best_score <= 0:
            return False
        self._model_table.selectRow(best_row)
        self._status_lbl.setText(f"已根据深链上下文定位到模型：{self._visible_models[best_row].name}")
        return True

    def _update_summary(self) -> None:
        total = len(self._all_models)
        archived = sum(1 for record in self._all_models if record.source_kind == "archived_training")
        base_models = sum(1 for record in self._all_models if record.source_kind == "base_model")
        manual_models = sum(1 for record in self._all_models if record.source_kind == "manual")
        defaults = sum(
            1
            for record in self._all_models
            if record.is_current_prediction or record.is_current_training
        )
        self._total_value_lbl.setText(str(total))
        self._archived_value_lbl.setText(str(archived))
        self._base_value_lbl.setText(str(base_models))
        self._manual_value_lbl.setText(str(manual_models))
        self._default_value_lbl.setText(str(defaults))

    def _refresh_release_status(self) -> None:
        if not hasattr(self, "_release_status_lbl"):
            return
        summary = self._model_library_callable("summarize_model_release_status", summarize_model_release_status)(project_root=self._project_root)
        records = self._model_library_callable("list_model_release_records", list_model_release_records)(project_root=self._project_root)
        latest_record = records[0] if records else None
        latest_model = summary.get("latest_model", "")
        latest_name = Path(latest_model).name if latest_model else "未发布"
        if summary.get("count", 0) <= 0:
            self._release_status_lbl.setText("尚未发布生产模型")
            return
        rollback_text = "可回滚" if summary.get("rollback_ready") else "已无可回滚版本"
        approval_text = (
            f"审批:{latest_record.approved_by or '系统'} 签名:{latest_record.release_signature or '-'}"
            if latest_record else "审批:-"
        )
        self._release_status_lbl.setText(
            f"最近发布: {latest_name} | {summary.get('latest_time', '-')} | {rollback_text} | {approval_text}"
        )

    def _refresh_tag_filter_options(self) -> None:
        if not hasattr(self, "_tag_filter_combo"):
            return
        current_value = self._tag_filter_combo.currentData() or "all"
        self._tag_filter_combo.blockSignals(True)
        self._tag_filter_combo.clear()
        self._tag_filter_combo.addItem("全部标签", userData="all")
        self._tag_filter_combo.addItem("未设置标签", userData="unset")
        for tag in collect_model_tags(self._all_models):
            self._tag_filter_combo.addItem(tag, userData=tag)
        index = self._tag_filter_combo.findData(current_value)
        self._tag_filter_combo.setCurrentIndex(index if index >= 0 else 0)
        self._tag_filter_combo.blockSignals(False)

    def _apply_filters(self, *_, preferred_path: str | None = None) -> None:
        keyword = self._keyword_edit.text().strip().lower()
        source_filter = self._source_combo.currentData() or "all"
        task_filter = self._task_filter_combo.currentData() if hasattr(self, "_task_filter_combo") else "all"
        tag_filter = self._tag_filter_combo.currentData() if hasattr(self, "_tag_filter_combo") else "all"
        self._visible_models = []
        for record in self._all_models:
            if source_filter == "current_default":
                if not (record.is_current_prediction or record.is_current_training):
                    continue
            elif source_filter != "all" and record.source_kind != source_filter:
                continue

            if task_filter == "unset":
                if record.task_type:
                    continue
            elif task_filter not in (None, "", "all") and record.task_type != task_filter:
                continue

            if tag_filter == "unset":
                if record.tags:
                    continue
            elif tag_filter not in (None, "", "all") and tag_filter not in record.tags:
                continue

            if keyword:
                search_targets = [
                    record.name.lower(),
                    record.relative_path.lower(),
                    record.task_label.lower(),
                    " ".join(record.tags).lower(),
                    record.note.lower(),
                    (record.latest_validation.dataset_path.lower() if record.latest_validation else ""),
                ]
                if not any(keyword in value for value in search_targets):
                    continue

            self._visible_models.append(record)

        self._visible_models = self._sort_records(self._visible_models)
        self._populate_table(preferred_path=preferred_path)

    def _sort_records(self, records: list[UnifiedModelRecord]) -> list[UnifiedModelRecord]:
        sort_mode = self._sort_combo.currentData() if hasattr(self, "_sort_combo") else "modified_desc"
        if sort_mode == "modified_asc":
            return sorted(records, key=lambda record: (record.modified_at, record.name.lower()))
        if sort_mode == "size_desc":
            return sorted(records, key=lambda record: (-record.size_bytes, record.name.lower()))
        if sort_mode == "size_asc":
            return sorted(records, key=lambda record: (record.size_bytes, record.name.lower()))
        if sort_mode == "name_asc":
            return sorted(records, key=lambda record: record.name.lower())
        if sort_mode == "name_desc":
            return sorted(records, key=lambda record: record.name.lower(), reverse=True)
        if sort_mode == "map50_desc":
            return sorted(
                records,
                key=lambda record: (
                    -validation_record_primary_metric_value(record.best_validation),
                    record.name.lower(),
                ),
            )
        return sorted(records, key=lambda record: (-record.modified_at, record.name.lower()))

    def _populate_table(self, *, preferred_path: str | None = None) -> None:
        current_record = self._selected_model()
        selected_rel_path = preferred_path or (current_record.relative_path if current_record else "")

        table = self._model_table
        with batch_table_update(table, block_signals=True):
            table.setRowCount(len(self._visible_models))
            for row, record in enumerate(self._visible_models):
                values = [
                    record.name,
                    record.source_label,
                    format_task_label(record.task_type),
                    format_validation_score(record),
                    format_validation_count(record),
                    format_status_text(record),
                    format_model_size(record.size_bytes),
                    format_model_time(record.modified_at),
                    record.relative_path,
                ]
                for col, value in enumerate(values):
                    item = QTableWidgetItem(value)
                    if col == 1:
                        item.setForeground(QColor(source_to_color(record.source_kind)))
                    if col == 3 and record.best_validation is not None:
                        item.setForeground(QColor("#10B981"))
                    table.setItem(row, col, item)

            selected_row = -1
            if selected_rel_path:
                for index, record in enumerate(self._visible_models):
                    if record.relative_path == selected_rel_path:
                        selected_row = index
                        break
            elif self._visible_models:
                selected_row = 0

            table.clearSelection()
            if selected_row >= 0:
                table.selectRow(selected_row)

        self._update_detail_panel()
        self._refresh_actions()
        self._refresh_status()

    def _refresh_status(self) -> None:
        total = len(self._all_models)
        visible = len(self._visible_models)
        if total <= 0:
            self._status_lbl.setText("统一模型目录中还没有可管理的 .pt 模型文件")
            return
        if visible == total:
            self._status_lbl.setText(f"当前共管理 {total} 个模型，来源均已收拢到 yolov8/weights")
            return
        self._status_lbl.setText(f"筛选结果 {visible}/{total}，可继续按来源、任务类型、标签或关键词缩小范围")

    def _selected_model(self) -> UnifiedModelRecord | None:
        row = self._model_table.currentRow()
        if row < 0 or row >= len(self._visible_models):
            return None
        return self._visible_models[row]

    def _selected_ab_experiment(self):
        if not hasattr(self, "_ab_table"):
            return None
        row = self._ab_table.currentRow()
        if row < 0 or row >= len(self._ab_experiments):
            return None
        return self._ab_experiments[row]

    def _profile_for_model_path(self, model_path: str | Path | None):
        path_text = str(model_path or "").strip()
        if not path_text:
            return None
        try:
            return self._model_library_callable("build_model_profile", build_model_profile)(path_text, config=self._config)
        except Exception:
            logger.debug("构建模型能力画像失败: %s", path_text, exc_info=True)
            return None

    def _profile_for_record(self, record: UnifiedModelRecord | None):
        if record is None:
            return None
        return self._profile_for_model_path(record.relative_path)

    def _capability_for_model_path(self, model_path: str | Path | None, capability: str) -> tuple[bool, str]:
        profile = self._profile_for_model_path(model_path)
        if profile is None:
            return False, "当前无法识别该模型的能力画像。"
        return profile.capability_enabled(capability), profile.capability_reason(capability)


__all__ = ["ModelLibraryStateCoreMixin"]
