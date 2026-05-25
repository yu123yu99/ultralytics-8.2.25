"""A/B experiment, comparison, and recommendation actions for the model library page."""

from __future__ import annotations

import logging

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QMessageBox

from yolov8.gui.utils.dialog_factory import DialogFactory
from yolov8.gui.widgets.model_library_page_helpers import (
    build_model_compare_text,
    delete_unified_model,
    group_archived_model_records,
    parse_tags_text,
    rank_model_validation_records,
    resolve_unified_model_dir,
    select_archived_model_cleanup_records,
    update_model_library_metadata,
)
from yolov8.gui.widgets.model_library_page_workers import ArchiveHistoricalModelsThread
from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.utils.model_artifacts import archive_historical_training_models
from yolov8.utils.ops_asset_ab import (
    create_model_ab_experiment,
    evaluate_model_ab_experiment,
    list_model_ab_experiments,
    mark_model_ab_experiment_applied,
    promote_model_ab_experiment,
    update_model_ab_runtime_metrics,
)
from yolov8.utils.ops_feature_hub import (
    apply_model_recommendation,
    publish_model_gray_release,
    recommend_model_for_dataset,
    rollback_latest_gray_release,
    run_operation_gate_check,
)


logger = logging.getLogger(__name__)




class ModelLibraryABActionMixin:
    """A/B experiment, comparison, and recommendation actions for the model library page."""

    def _on_create_ab_experiment(self) -> None:
        record = self._selected_model()
        if record is None:
            ToastNotification.show_message("请先选择一个候选模型", level="INFO")
            return
        baseline_model_path = str(self._config.get("prediction.model_path", "") or "")
        if not baseline_model_path:
            ToastNotification.show_message("当前还没有推理默认模型，无法生成 A/B 灰度方案", level="WARN")
            return
        try:
            profile = self._profile_for_record(record)
            if profile is None or not profile.capability_enabled("ab_test"):
                ToastNotification.show_message(profile.capability_reason("ab_test") if profile is not None else "当前无法识别候选模型的 A/B 能力。", level="WARN")
                return
            baseline_ready, baseline_reason = self._capability_for_model_path(baseline_model_path, "ab_test")
            if not baseline_ready:
                ToastNotification.show_message(baseline_reason or "当前推理默认模型暂不支持 A/B 实验。", level="WARN")
                return
            experiment = self._model_library_callable("create_model_ab_experiment", create_model_ab_experiment)(
                record.relative_path,
                baseline_model_path=baseline_model_path,
                site_name=self._ab_site_edit.text().strip() if hasattr(self, "_ab_site_edit") else "",
                camera_name=self._ab_camera_edit.text().strip() if hasattr(self, "_ab_camera_edit") else "",
                traffic_ratio=self._ab_ratio_spin.value() if hasattr(self, "_ab_ratio_spin") else 30,
                task_type=record.task_type,
                dataset_path=(record.latest_validation.dataset_path if record.latest_validation else ""),
                records=self._all_models,
                project_root=self._project_root,
            )
        except Exception as exc:
            logger.exception("生成模型 A/B 灰度方案失败")
            ToastNotification.show_message(f"生成 A/B 灰度方案失败：{exc}", level="ERROR")
            return
        self._all_ab_experiments = list(self._model_library_callable("list_model_ab_experiments", list_model_ab_experiments)(project_root=self._project_root, limit=50))
        self._refresh_ab_table()
        self._update_detail_panel()
        self._status_lbl.setText(f"已生成模型 A/B 灰度方案：{experiment.candidate_model_name}")
        ToastNotification.show_message(f"已生成 A/B 灰度方案：{experiment.candidate_model_name}", level="OK")

    def _on_apply_ab_candidate(self) -> None:
        experiment = self._selected_ab_experiment()
        if experiment is None:
            ToastNotification.show_message("请先在 A/B 灰度实验台中选择一条实验方案", level="INFO")
            return
        record = self._selected_model()
        if record is None or record.relative_path != experiment.candidate_model_path:
            for row, item in enumerate(self._visible_models):
                if item.relative_path == experiment.candidate_model_path:
                    self._model_table.selectRow(row)
                    record = item
                    break
        if record is None:
            ToastNotification.show_message("候选模型已不在当前列表中，无法采纳", level="WARN")
            return
        self._on_set_prediction_default()
        try:
            self._model_library_callable("mark_model_ab_experiment_applied", mark_model_ab_experiment_applied)(experiment.experiment_id, project_root=self._project_root)
        except Exception:
            logger.debug("A/B 灰度实验采纳标记写入失败", exc_info=True)
        self._all_ab_experiments = list(self._model_library_callable("list_model_ab_experiments", list_model_ab_experiments)(project_root=self._project_root, limit=50))
        self._refresh_ab_table()
        self._update_detail_panel()

    def _on_update_ab_metrics(self) -> None:
        experiment = self._selected_ab_experiment()
        if experiment is None:
            ToastNotification.show_message("请先选择一条 A/B 灰度实验", level="INFO")
            return
        try:
            updated = self._model_library_callable("update_model_ab_runtime_metrics", update_model_ab_runtime_metrics)(
                experiment.experiment_id,
                baseline_fps=self._ab_baseline_fps_spin.value() if hasattr(self, "_ab_baseline_fps_spin") else 0.0,
                candidate_fps=self._ab_candidate_fps_spin.value() if hasattr(self, "_ab_candidate_fps_spin") else 0.0,
                baseline_alert_rate=self._ab_baseline_alert_spin.value() if hasattr(self, "_ab_baseline_alert_spin") else 0.0,
                candidate_alert_rate=self._ab_candidate_alert_spin.value() if hasattr(self, "_ab_candidate_alert_spin") else 0.0,
                baseline_hit_rate=self._ab_baseline_hit_spin.value() if hasattr(self, "_ab_baseline_hit_spin") else 0.0,
                candidate_hit_rate=self._ab_candidate_hit_spin.value() if hasattr(self, "_ab_candidate_hit_spin") else 0.0,
                stop_loss_alert_increase_pct=self._ab_stop_loss_alert_spin.value() if hasattr(self, "_ab_stop_loss_alert_spin") else 20.0,
                stop_loss_fps_drop_pct=self._ab_stop_loss_fps_spin.value() if hasattr(self, "_ab_stop_loss_fps_spin") else 15.0,
                stop_loss_hit_rate_drop_pct=self._ab_stop_loss_hit_spin.value() if hasattr(self, "_ab_stop_loss_hit_spin") else 10.0,
                project_root=self._project_root,
            )
        except Exception as exc:
            logger.exception("写入 A/B 实时指标失败")
            ToastNotification.show_message(f"写入线上指标失败：{exc}", level="ERROR")
            return
        self._all_ab_experiments = list(self._model_library_callable("list_model_ab_experiments", list_model_ab_experiments)(project_root=self._project_root, limit=50))
        self._refresh_ab_table()
        self._update_detail_panel()
        self._load_ab_runtime_editors(updated)
        ToastNotification.show_message("已写入 A/B 实时线上指标", level="OK")

    def _on_evaluate_ab_experiment(self) -> None:
        experiment = self._selected_ab_experiment()
        if experiment is None:
            ToastNotification.show_message("请先选择一条 A/B 灰度实验", level="INFO")
            return
        try:
            evaluated = self._model_library_callable("evaluate_model_ab_experiment", evaluate_model_ab_experiment)(experiment.experiment_id, project_root=self._project_root)
        except Exception as exc:
            logger.exception("评估 A/B 灰度实验失败")
            ToastNotification.show_message(f"评估 A/B 灰度实验失败：{exc}", level="ERROR")
            return
        self._all_ab_experiments = list(self._model_library_callable("list_model_ab_experiments", list_model_ab_experiments)(project_root=self._project_root, limit=50))
        self._refresh_ab_table()
        self._update_detail_panel()
        self._load_ab_runtime_editors(evaluated)
        ToastNotification.show_message(f"A/B 评估完成：{evaluated.runtime_status}", level="OK" if not evaluated.stop_loss_triggered else "WARN")

    def _on_compare_with_best(self) -> None:
        record = self._selected_model()
        if record is None:
            ToastNotification.show_message("请先选择一个模型", level="INFO")
            return
        if record.best_validation is None:
            ToastNotification.show_message("当前模型还没有验证记录，请先在模型验证页完成一次验证", level="WARN")
            return

        ranked_records = self._model_library_callable("rank_model_validation_records", rank_model_validation_records)(self._all_models)
        if not ranked_records:
            ToastNotification.show_message("模型库还没有可用于排行榜的验证记录", level="INFO")
            return

        best_record = ranked_records[0]
        self._detail_text.setPlainText(self._model_library_callable("build_model_compare_text", build_model_compare_text)(record, best_record))
        if best_record.relative_path == record.relative_path:
            ToastNotification.show_message("当前模型已是验证排行榜最佳模型", level="OK")
        else:
            ToastNotification.show_message("已生成当前模型与排行榜最佳模型的对比", level="OK")

    def _on_recommend_default_model(self) -> None:
        dataset_path = str(self._config.get("paths.data_config", "") or "")
        task_filter = self._task_filter_combo.currentData() if hasattr(self, "_task_filter_combo") else ""
        task_type = "" if task_filter in (None, "", "all", "unset") else str(task_filter)
        recommendation = self._model_library_callable("recommend_model_for_dataset", recommend_model_for_dataset)(
            dataset_path,
            task_type,
            config=self._config,
            project_root=self._project_root,
            records=self._all_models,
        )
        if recommendation.record is None:
            ToastNotification.show_message("模型库中暂时没有可推荐的模型", level="WARN")
            return

        try:
            rel_path = self._model_library_callable("apply_model_recommendation", apply_model_recommendation)(self._config, recommendation)
        except Exception as exc:
            logger.exception("应用智能推荐模型失败")
            ToastNotification.show_message(f"应用推荐模型失败：{exc}", level="ERROR")
            return

        record = recommendation.record
        self._refresh_models(show_toast=False, preferred_path=rel_path)
        reason_text = "\n".join(f"- {reason}" for reason in recommendation.reasons) or "- 暂无额外原因"
        self._detail_text.setPlainText(
            "\n".join(
                [
                    "模型智能推荐结果",
                    "",
                    f"推荐模型: {record.name}",
                    f"推荐评分: {recommendation.score:.2f}",
                    f"目标数据集: {dataset_path or '-'}",
                    f"任务类型: {task_type or '未限定'}",
                    "",
                    "推荐理由:",
                    reason_text,
                    "",
                    f"已写入推理默认模型: {rel_path}",
                ]
            )
        )
        ToastNotification.show_message(f"已将智能推荐模型设为推理默认：{record.name}", level="OK")
        self.prediction_default_changed.emit(rel_path)


__all__ = ["ModelLibraryABActionMixin"]
