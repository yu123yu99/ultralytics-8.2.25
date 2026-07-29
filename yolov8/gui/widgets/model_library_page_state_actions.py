#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Action enablement helpers for the model library page."""
from __future__ import annotations

from yolov8.gui.widgets.model_library_page_state_common import summarize_model_release_status


class ModelLibraryStateActionMixin:
    """Action enablement helpers for the model library page."""

    def _refresh_actions(self) -> None:
        record = self._selected_model()
        has_record = record is not None
        selected_profile = self._profile_for_record(record)
        predict_ready = bool(selected_profile and selected_profile.capability_enabled("predict"))
        predict_reason = "" if predict_ready else (selected_profile.capability_reason("predict") if selected_profile is not None else "当前未选中模型。")
        train_ready = bool(selected_profile and selected_profile.capability_enabled("train"))
        train_reason = "" if train_ready else (selected_profile.capability_reason("train") if selected_profile is not None else "当前未选中模型。")
        ab_ready = bool(selected_profile and selected_profile.capability_enabled("ab_test"))
        ab_reason = "" if ab_ready else (selected_profile.capability_reason("ab_test") if selected_profile is not None else "当前未选中模型。")
        release_ready = bool(selected_profile and selected_profile.capability_enabled("release"))
        release_reason = "" if release_ready else (selected_profile.capability_reason("release") if selected_profile is not None else "当前未选中模型。")

        self._set_prediction_btn.setEnabled(has_record and predict_ready)
        self._set_prediction_btn.setToolTip("" if has_record and predict_ready else predict_reason)
        self._set_training_btn.setEnabled(has_record and train_ready)
        self._set_training_btn.setToolTip("" if has_record and train_ready else train_reason)
        if hasattr(self, "_compare_best_btn"):
            has_ranked_models = any(item.best_validation is not None for item in self._all_models)
            self._compare_best_btn.setEnabled(has_record and has_ranked_models)
        if hasattr(self, "_recommend_btn"):
            self._recommend_btn.setEnabled(any(item.best_validation is not None for item in self._all_models))
        if hasattr(self, "_publish_release_btn"):
            self._publish_release_btn.setEnabled(has_record and release_ready)
            self._publish_release_btn.setToolTip("" if has_record and release_ready else release_reason)
        if hasattr(self, "_ab_experiment_btn"):
            current_prediction = str(self._config.get("prediction.model_path", "") or "")
            current_prediction_ready, current_prediction_reason = self._capability_for_model_path(current_prediction, "ab_test")
            ab_button_reason = ab_reason or current_prediction_reason or "当前无法发起 A/B 实验。"
            self._ab_experiment_btn.setEnabled(
                has_record
                and ab_ready
                and bool(current_prediction)
                and current_prediction != record.relative_path
                and current_prediction_ready
            )
            self._ab_experiment_btn.setToolTip(
                "" if self._ab_experiment_btn.isEnabled() else ab_button_reason
            )
        if hasattr(self, "_ab_apply_btn"):
            experiment = self._selected_ab_experiment()
            candidate_predict_ready, candidate_predict_reason = self._capability_for_model_path(
                getattr(experiment, "candidate_model_path", "") if experiment is not None else "",
                "predict",
            )
            self._ab_apply_btn.setEnabled(has_record and experiment is not None and candidate_predict_ready)
            self._ab_apply_btn.setToolTip(
                "" if self._ab_apply_btn.isEnabled() else candidate_predict_reason or "当前候选模型无法切换为推理默认模型。"
            )
        if hasattr(self, "_ab_metrics_btn"):
            self._ab_metrics_btn.setEnabled(self._selected_ab_experiment() is not None)
        if hasattr(self, "_ab_evaluate_btn"):
            self._ab_evaluate_btn.setEnabled(self._selected_ab_experiment() is not None)
        if hasattr(self, "_ab_promote_btn"):
            experiment = self._selected_ab_experiment()
            candidate_release_ready, candidate_release_reason = self._capability_for_model_path(
                getattr(experiment, "candidate_model_path", "") if experiment is not None else "",
                "release",
            )
            self._ab_promote_btn.setEnabled(
                experiment is not None
                and not bool(getattr(experiment, "promoted_release_id", ""))
                and candidate_release_ready
            )
            self._ab_promote_btn.setToolTip(
                "" if self._ab_promote_btn.isEnabled() else candidate_release_reason or "当前候选模型暂不支持转正式发布。"
            )
        if hasattr(self, "_rollback_release_btn"):
            self._rollback_release_btn.setEnabled(
                self._model_library_callable("summarize_model_release_status", summarize_model_release_status)(project_root=self._project_root).get("rollback_ready", False)
            )
        self._cleanup_btn.setEnabled(any(item.source_kind == "archived_training" for item in self._all_models))
        self._delete_btn.setEnabled(
            has_record and not (record.is_current_prediction or record.is_current_training)
        )
        self._set_metadata_editor_enabled(has_record)


__all__ = ["ModelLibraryStateActionMixin"]
