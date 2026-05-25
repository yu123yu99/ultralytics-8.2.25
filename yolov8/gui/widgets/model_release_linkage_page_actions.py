#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Release action handlers for ModelReleaseLinkagePage."""

from __future__ import annotations

from pathlib import Path

from yolov8.gui.widgets.model_release_linkage_page_common import page_attr as _page_attr


def _on_generate_recommendation(self) -> None:
    task_type = getattr(self._selected_model_record(), "task_type", "") or ""
    self._recommendation = _page_attr("recommend_model_for_dataset")(
        self._dataset_edit.text().strip(),
        task_type,
        config=self._config,
        project_root=self._project_root,
        records=self._all_models,
    )
    self._refresh_detail()
    if getattr(self._recommendation, "record", None) is None:
        _page_attr("ToastNotification").show_message("当前还没有可推荐的模型", level="WARN")
    else:
        _page_attr("ToastNotification").show_message(f"已生成推荐模型：{self._recommendation.record.name}", level="OK")

def _on_publish_selected_model(self) -> None:
    record = self._selected_model_record()
    if record is None:
        _page_attr("ToastNotification").show_message("请先选择要发布的模型", level="INFO")
        return
    profile = self._profile_for_record(record)
    if profile is None or not profile.capability_enabled("release"):
        _page_attr("ToastNotification").show_message(profile.capability_reason("release") if profile is not None else "当前无法识别该模型的发布能力。", level="WARN")
        return
    approver = self._approver_edit.text().strip()
    if not approver:
        _page_attr("ToastNotification").show_message("灰度发布前请填写审批人", level="WARN")
        return
    gate = _page_attr("run_operation_gate_check")(
        "model_publish",
        project_root=self._project_root,
        model_path=record.relative_path,
        dataset_path=self._dataset_edit.text().strip(),
    )
    if not gate.allowed:
        self._detail_text.setPlainText(
            "\n".join(
                [
                    "模型发布门禁未通过",
                    "",
                    *[f"- {item}" for item in gate.issues],
                    "",
                    *[f"- {item}" for item in gate.suggestions],
                ]
            )
        )
        _page_attr("ToastNotification").show_message("模型发布门禁未通过", level="WARN")
        return
    release = _page_attr("publish_model_gray_release")(
        record.relative_path,
        config=self._config,
        dataset_path=self._dataset_edit.text().strip(),
        operator="模型发布联动页",
        note=self._note_edit.text().strip(),
        approved_by=approver,
        project_root=self._project_root,
    )
    self._refresh_page()
    self._status_lbl.setText(f"已发布灰度模型：{Path(str(getattr(release, 'model_path', '') or '')).name}")
    _page_attr("ToastNotification").show_message(f"已灰度发布：{record.name}", level="OK")
    self.prediction_default_changed.emit(record.relative_path)

def _on_evaluate_observations(self) -> None:
    selected_release = self._effective_release()
    records = _page_attr("evaluate_model_release_observation_windows")(
        project_root=self._project_root,
        release_id=str(getattr(selected_release, "release_id", "") or "") if selected_release is not None else None,
    )
    if selected_release is not None:
        _page_attr("build_model_release_effect_review_v2")(project_root=self._project_root, release_id=selected_release.release_id)
    self._refresh_page()
    _page_attr("ToastNotification").show_message(f"已完成 {len(records)} 条上线观察评估", level="OK")

def _on_evaluate_selected_ab(self) -> None:
    experiment = self._selected_ab_experiment()
    if experiment is None:
        _page_attr("ToastNotification").show_message("请先选择一条 A/B 实验", level="INFO")
        return
    record = _page_attr("evaluate_model_ab_experiment")(experiment.experiment_id, project_root=self._project_root)
    self._refresh_page()
    _page_attr("ToastNotification").show_message(
        f"A/B 评估完成：{record.runtime_status}",
        level="OK" if not getattr(record, "stop_loss_triggered", False) else "WARN",
    )

def _on_promote_selected_ab(self) -> None:
    experiment = self._selected_ab_experiment()
    if experiment is None:
        _page_attr("ToastNotification").show_message("请先选择一条 A/B 实验", level="INFO")
        return
    candidate_profile = self._profile_for_model_path(getattr(experiment, "candidate_model_path", ""))
    if candidate_profile is None or not candidate_profile.capability_enabled("release"):
        _page_attr("ToastNotification").show_message(candidate_profile.capability_reason("release") if candidate_profile is not None else "当前候选模型暂不支持转正式发布。", level="WARN")
        return
    approver = self._approver_edit.text().strip()
    if not approver:
        _page_attr("ToastNotification").show_message("转正式发布前请填写审批人", level="WARN")
        return
    promoted = _page_attr("promote_model_ab_experiment")(
        experiment.experiment_id,
        config=self._config,
        approved_by=approver,
        note=self._note_edit.text().strip() or "模型发布联动页执行 A/B 转正式发布",
        project_root=self._project_root,
    )
    self._refresh_page()
    _page_attr("ToastNotification").show_message(f"已将 {promoted.candidate_model_name} 转正式发布", level="OK")
    self.prediction_default_changed.emit(promoted.candidate_model_path)

def _on_approve_selected_rollback(self) -> None:
    approval = self._selected_approval()
    if approval is None:
        _page_attr("ToastNotification").show_message("请先选择一条回滚审批", level="INFO")
        return
    approver = self._approver_edit.text().strip()
    if not approver:
        _page_attr("ToastNotification").show_message("审批前请填写审批人", level="WARN")
        return
    updated = _page_attr("approve_model_rollback_approval")(
        approval_id=approval.approval_id,
        config=self._config,
        operator=approver,
        note=self._note_edit.text().strip() or "模型发布联动页审批通过",
        project_root=self._project_root,
    )
    self._refresh_page()
    _page_attr("ToastNotification").show_message(f"回滚审批状态已更新：{updated.status}", level="OK")
    if str(getattr(updated, "status", "") or "") == "已执行" and str(getattr(updated, "rollback_target_model", "") or ""):
        self.prediction_default_changed.emit(str(updated.rollback_target_model or ""))

def _on_reject_selected_rollback(self) -> None:
    approval = self._selected_approval()
    if approval is None:
        _page_attr("ToastNotification").show_message("请先选择一条回滚审批", level="INFO")
        return
    approver = self._approver_edit.text().strip()
    if not approver:
        _page_attr("ToastNotification").show_message("驳回前请填写审批人", level="WARN")
        return
    updated = _page_attr("reject_model_rollback_approval")(
        approval_id=approval.approval_id,
        operator=approver,
        reason=self._note_edit.text().strip() or "模型发布联动页驳回",
        project_root=self._project_root,
    )
    self._refresh_page()
    _page_attr("ToastNotification").show_message(f"已驳回回滚审批：{updated.status}", level="OK")


_ACTION_METHODS = ('_on_generate_recommendation', '_on_publish_selected_model', '_on_evaluate_observations', '_on_evaluate_selected_ab', '_on_promote_selected_ab', '_on_approve_selected_rollback', '_on_reject_selected_rollback')


def install_model_release_linkage_page_actions(page_cls) -> None:
    for name in _ACTION_METHODS:
        setattr(page_cls, name, globals()[name])


__all__ = ["install_model_release_linkage_page_actions"]
