"""Default switch and promotion actions for the model library page."""

from __future__ import annotations

import logging
from typing import Callable

from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.utils.ops_asset_ab import list_model_ab_experiments, promote_model_ab_experiment
from yolov8.utils.ops_feature_hub import run_operation_gate_check

logger = logging.getLogger(__name__)


def _model_library_callable(page, name: str, fallback: Callable) -> Callable:
    resolver = getattr(page, "_model_library_callable", None)
    if callable(resolver):
        return resolver(name, fallback)
    return fallback


def _model_library_on_set_prediction_default(self) -> None:
    record = self._selected_model()
    if record is None:
        ToastNotification.show_message("请先选择一个模型", level="INFO")
        return

    profile = self._profile_for_record(record)
    if profile is None or not profile.capability_enabled("predict"):
        ToastNotification.show_message(
            profile.capability_reason("predict") if profile is not None else "当前无法识别该模型的推理能力。",
            level="WARN",
        )
        return

    gate = _model_library_callable(self, "run_operation_gate_check", run_operation_gate_check)(
        "model_default_switch",
        project_root=self._project_root,
        model_path=record.relative_path,
        default_scope="推理",
    )
    if not gate.allowed:
        self._detail_text.setPlainText(
            "\n".join(["默认模型切换门禁未通过", "", *[f"- {item}" for item in gate.issues]])
        )
        ToastNotification.show_message("推理默认模型门禁未通过", level="WARN")
        return

    try:
        self._config.set_model_path(record.relative_path)
        self._config.save()
    except Exception as exc:
        logger.exception("写入推理默认模型失败")
        ToastNotification.show_message(f"设置推理默认模型失败：{exc}", level="ERROR")
        return

    self._refresh_models(show_toast=False, preferred_path=record.relative_path)
    ToastNotification.show_message(f"已将 {record.name} 设为当前推理默认模型", level="OK")
    self.prediction_default_changed.emit(record.relative_path)


def _model_library_on_set_training_default(self) -> None:
    record = self._selected_model()
    if record is None:
        ToastNotification.show_message("请先选择一个模型", level="INFO")
        return

    profile = self._profile_for_record(record)
    if profile is None or not profile.capability_enabled("train"):
        ToastNotification.show_message(
            profile.capability_reason("train") if profile is not None else "当前无法识别该模型的训练能力。",
            level="WARN",
        )
        return

    gate = _model_library_callable(self, "run_operation_gate_check", run_operation_gate_check)(
        "model_default_switch",
        project_root=self._project_root,
        model_path=record.relative_path,
        default_scope="训练",
    )
    if not gate.allowed:
        self._detail_text.setPlainText(
            "\n".join(["默认模型切换门禁未通过", "", *[f"- {item}" for item in gate.issues]])
        )
        ToastNotification.show_message("训练默认模型门禁未通过", level="WARN")
        return

    try:
        self._config.set("training.model_path", record.relative_path)
        self._config.save()
    except Exception as exc:
        logger.exception("写入训练默认模型失败")
        ToastNotification.show_message(f"设置训练默认模型失败：{exc}", level="ERROR")
        return

    self._refresh_models(show_toast=False, preferred_path=record.relative_path)
    ToastNotification.show_message(f"已将 {record.name} 设为当前训练默认模型", level="OK")
    self.training_default_changed.emit(record.relative_path)


def _model_library_on_promote_ab_experiment(self) -> None:
    experiment = self._selected_ab_experiment()
    if experiment is None:
        ToastNotification.show_message("请先选择一条 A/B 灰度实验", level="INFO")
        return

    record = next(
        (item for item in self._all_models if item.relative_path == getattr(experiment, "candidate_model_path", "")),
        None,
    )
    profile = self._profile_for_record(record)
    if profile is None or not profile.capability_enabled("release"):
        ToastNotification.show_message(
            profile.capability_reason("release") if profile is not None else "当前候选模型暂不支持转正式发布。",
            level="WARN",
        )
        return

    approver = self._release_approver_edit.text().strip() if hasattr(self, "_release_approver_edit") else ""
    if not approver:
        ToastNotification.show_message("转正式发布前请填写审批人", level="WARN")
        return
    note = self._release_note_edit.text().strip() if hasattr(self, "_release_note_edit") else ""

    try:
        promoted = _model_library_callable(self, "promote_model_ab_experiment", promote_model_ab_experiment)(
            experiment.experiment_id,
            config=self._config,
            approved_by=approver,
            note=note or "模型库执行 A/B 转正式发布",
            project_root=self._project_root,
        )
    except Exception as exc:
        logger.exception("模型 A/B 转正式发布失败")
        ToastNotification.show_message(f"A/B 转正式发布失败：{exc}", level="ERROR")
        return

    self._all_ab_experiments = list(_model_library_callable(self, "list_model_ab_experiments", list_model_ab_experiments)(project_root=self._project_root, limit=50))
    self._refresh_ab_table()
    self._update_detail_panel()
    self._detail_text.setPlainText(
        "\n".join(
            [
                "A/B 灰度实验转正式发布已完成",
                "",
                f"候选模型: {promoted.candidate_model_name}",
                f"发布记录: {promoted.promoted_release_id or '-'}",
                f"转正时间: {getattr(promoted, 'promoted_at', '') or '-'}",
                f"审批人: {approver}",
                f"备注: {note or '-'}",
            ]
        )
    )
    self._status_lbl.setText(f"已将模型 {promoted.candidate_model_name} 转正式发布")
    ToastNotification.show_message(f"已将 {promoted.candidate_model_name} 转为正式发布模型", level="OK")
    self.prediction_default_changed.emit(promoted.candidate_model_path)



def install_model_library_default_actions(page_cls) -> None:
    page_cls._on_set_prediction_default = _model_library_on_set_prediction_default
    page_cls._on_set_training_default = _model_library_on_set_training_default
    page_cls._on_promote_ab_experiment = _model_library_on_promote_ab_experiment


__all__ = ["install_model_library_default_actions"]
