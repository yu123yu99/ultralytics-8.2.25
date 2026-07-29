#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Model/data selection, capability, and metric-card state for ValidatePage."""
from __future__ import annotations

from yolov8.gui.widgets.validate_page_common import (
    Path,
    QFileDialog,
    ToastNotification,
    _page_attr,
    build_capability_hint,
    default_validation_metric_cards,
    infer_model_task_type,
    logger,
    populate_yolo_support_panel,
    resolve_unified_model_dir,
    task_prefers_directory_dataset,
)


class ValidatePageStateMixin:
    """Model/data selection, capability, and metric-card state for ValidatePage."""

    def _resolve_preferred_model_path(self) -> str:
        trained_model = _page_attr("find_preferred_trained_model")(self._config)
        if trained_model:
            return trained_model
        configured_model = str(self._config.get_model_path("") or "").strip()
        available_model = str(_page_attr("resolve_available_model_path")(self._config) or "").strip()
        if not configured_model:
            return available_model
        if not available_model or available_model == configured_model:
            return configured_model

        configured_family = _page_attr("infer_model_family")(configured_model)
        available_family = _page_attr("infer_model_family")(available_model)
        configured_task = _page_attr("infer_model_task_type")(configured_model)
        available_task = _page_attr("infer_model_task_type")(available_model)
        if (configured_family, configured_task) == (available_family, available_task):
            return available_model
        return configured_model

    def _apply_model_path(self, model_path: str) -> None:
        self._model_path = model_path
        if hasattr(self, "_model_path_lbl"):
            self._model_path_lbl.setText(Path(model_path).name if model_path else "— 未选择 —")
            self._model_path_lbl.setToolTip(model_path or "")
        if hasattr(self, "_result_labels"):
            self._reset_metric_schema()
        self._refresh_model_capability_state()

    def _current_task_type(self) -> str:
        return infer_model_task_type(self._model_path or "")

    def _can_export_hard_examples(self) -> bool:
        profile = self._capability_profile
        return (
            profile.task_type == "detect"
            and profile.loader_name == "YOLO"
            and profile.capability_enabled("validate")
            and profile.capability_enabled("predict")
        )

    def _refresh_model_capability_state(self) -> None:
        self._capability_profile = _page_attr("build_model_profile")(
            self._model_path or self._resolve_preferred_model_path(),
            config=self._config,
        )
        self._refresh_support_panel()
        can_validate = self._capability_profile.capability_enabled("validate")
        validate_hint = build_capability_hint(self._capability_profile, "validate")
        if hasattr(self, "_btn_val"):
            self._btn_val.setEnabled(can_validate)
            self._btn_val.setToolTip("" if can_validate else validate_hint)

        can_export_miss = self._can_export_hard_examples()
        export_hint = (
            "漏检导出当前仅支持由 Ultralytics 统一加载器处理、且具备验证和推理能力的目标检测模型。"
            if not can_export_miss
            else ""
        )
        if hasattr(self, "_btn_export"):
            self._btn_export.setEnabled(can_export_miss)
            self._btn_export.setToolTip(export_hint)

        if hasattr(self, "_progress_msg") and not getattr(self, "_thread", None):
            if can_validate:
                self._progress_msg.setText(
                    f"当前模型：{self._capability_profile.version} / {self._capability_profile.task_label}"
                )
            else:
                self._progress_msg.setText(validate_hint)

    def _refresh_support_panel(self) -> None:
        table = getattr(self, "_support_table", None)
        summary = getattr(self, "_support_summary_lbl", None)
        if table is None:
            return

        profiles = _page_attr("build_yolo_support_matrix")(config=self._config)
        populate_yolo_support_panel(
            table,
            summary,
            profiles=profiles,
            current_profile=self._capability_profile,
            summary_prefix="当前验证工作流已关联",
        )

    def _update_data_path_label(self) -> None:
        if not hasattr(self, "_data_path_lbl"):
            return
        if self._data_path:
            self._data_path_lbl.setText(Path(self._data_path).name)
            self._data_path_lbl.setToolTip(self._data_path)
        else:
            self._data_path_lbl.setText("— 未选择 —")
            self._data_path_lbl.setToolTip("")

    def _apply_result_cards(self, cards: list[tuple[str, float | None]]) -> None:
        ordered_keys = tuple(self._result_labels.keys())
        for idx, key in enumerate(ordered_keys):
            caption_widget = getattr(self, "_result_caption_labels", {}).get(key)
            value_widget = self._result_labels[key]
            if idx < len(cards):
                caption, value = cards[idx]
            else:
                caption, value = ("未使用", None)
            if caption_widget is not None:
                caption_widget.setText(str(caption))
            value_widget.setText("—" if value is None else f"{float(value):.4f}")

    def _reset_metric_schema(self, task_type: str | None = None) -> None:
        self._apply_result_cards(default_validation_metric_cards(task_type or self._current_task_type()))

    def refresh_preferred_model_path(self, force: bool = False) -> str:
        preferred = self._resolve_preferred_model_path()
        if force or not self._model_path or self._model_path == self._preferred_model_path:
            self._apply_model_path(preferred)
        self._preferred_model_path = preferred
        return preferred

    def apply_navigation_context(self, context: dict | None) -> None:
        self._navigation_context = dict(context or {})
        model_path = str(
            self._navigation_context.get("model_path", "")
            or self._navigation_context.get("preferred_path", "")
            or self._navigation_context.get("reference_path", "")
            or ""
        )
        dataset_path = str(self._navigation_context.get("dataset_path", "") or "")
        report_key = str(self._navigation_context.get("report_key", "") or "")
        if model_path:
            self._apply_model_path(model_path)
        if dataset_path:
            self._data_path = dataset_path
            if hasattr(self, "_data_path_lbl"):
                self._data_path_lbl.setText(Path(dataset_path).name)
                self._data_path_lbl.setToolTip(dataset_path)
        if report_key and getattr(self, "_report_list", None) is not None:
            self._refresh_report_center(preferred_key=report_key)

    def _on_use_trained_model(self) -> None:
        preferred = self._resolve_preferred_model_path()
        if not preferred:
            ToastNotification.show_message("暂未发现可用的训练模型。", level="WARN")
            return
        self._preferred_model_path = preferred
        self._apply_model_path(preferred)
        ToastNotification.show_message(
            f"已切换到最近训练模型：{Path(preferred).name}",
            level="OK",
        )

    def _on_use_recommended_model(self) -> None:
        recommendation = _page_attr("recommend_model_for_dataset")(
            self._data_path,
            self._current_task_type(),
            config=self._config,
        )
        if recommendation.record is None:
            ToastNotification.show_message("模型库中暂时没有可推荐的模型", level="WARN")
            return

        record = recommendation.record
        try:
            self._config.set_model_path(record.relative_path)
            self._config.save()
        except Exception as exc:
            logger.warning("保存推荐模型为推理默认失败: %s", exc)
            ToastNotification.show_message(f"推荐模型切换失败：{exc}", level="ERROR")
            return

        self._preferred_model_path = record.relative_path
        self._apply_model_path(record.relative_path)
        reason_text = "；".join(recommendation.reasons[:3]) or "综合验证记录最优"
        ToastNotification.show_message(
            f"已切换到推荐模型并设为推理默认：{record.name}（{reason_text}）",
            level="OK",
        )

    def _on_choose_model(self) -> None:
        start_dir = ""
        if self._model_path:
            start_dir = str(Path(self._model_path).parent)
        if not start_dir:
            start_dir = str(resolve_unified_model_dir(create=True))
        p, _ = QFileDialog.getOpenFileName(self, "选择模型权重", start_dir, "权重文件 (*.pt)")
        if p:
            self._apply_model_path(p)

    def _on_choose_data(self) -> None:
        task_type = self._current_task_type()
        start_dir = str(Path(self._data_path).parent) if self._data_path else ""
        if task_prefers_directory_dataset(task_type):
            path = QFileDialog.getExistingDirectory(self, "选择分类数据集目录", start_dir)
        else:
            path, _ = QFileDialog.getOpenFileName(
                self,
                "选择数据集配置",
                start_dir,
                "YAML 文件 (*.yaml *.yml)",
            )
        if path:
            self._data_path = path
            self._update_data_path_label()


__all__ = ["ValidatePageStateMixin"]
