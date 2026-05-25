#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Model/data selection, capability, and metric-card state for ValidatePage."""
from __future__ import annotations

from yolov8.gui.widgets.validate_page_common import *  # noqa: F401,F403


class ValidatePageStateMixin:
    """Model/data selection, capability, and metric-card state for ValidatePage."""

    def _resolve_preferred_model_path(self) -> str:
        trained_model = _page_attr("find_preferred_trained_model")(self._config)
        if trained_model:
            return trained_model
        return self._config.get_model_path("yolov8/weights/yolov8n.pt")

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

        can_export_miss = self._capability_profile.task_type == "detect" and can_validate
        export_hint = "漏检导出当前仅支持目标检测验证结果。" if not can_export_miss else ""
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
        table.setRowCount(len(profiles))
        for row, profile in enumerate(profiles):
            values = [profile.version, profile.task_label]
            values.extend("支持" if profile.capability_enabled(name) else "灰置" for name in capability_names)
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
                    enabled = values[col] == "支持"
                    item.setForeground(QColor("#10B981" if enabled else "#F59E0B"))
                table.setItem(row, col, item)

        if summary is not None:
            enabled_count = sum(
                1
                for profile in profiles
                for name in capability_names
                if profile.capability_enabled(name)
            )
            total_count = len(profiles) * len(capability_names)
            summary.setText(
                f"当前验证工作流已关联 {len(profiles)} 个家族/任务条目，已开放能力 {enabled_count}/{total_count}。"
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
        p, _ = QFileDialog.getOpenFileName(
            self, "选择模型权重", start_dir, "权重文件 (*.pt)")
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
