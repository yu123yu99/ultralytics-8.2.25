"""Release, rollback, default switch, and delete actions for the model library page."""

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




class ModelLibraryReleaseActionMixin:
    """Release, rollback, default switch, and delete actions for the model library page."""

    def _on_publish_gray_release(self) -> None:
        record = self._selected_model()
        if record is None:
            ToastNotification.show_message("请先选择一个模型", level="INFO")
            return
        approver = self._release_approver_edit.text().strip() if hasattr(self, "_release_approver_edit") else ""
        if not approver:
            ToastNotification.show_message("灰度发布前请填写审批人，用于生产追责和签名", level="WARN")
            return
        release_note = self._release_note_edit.text().strip() if hasattr(self, "_release_note_edit") else ""
        dataset_path = str(self._config.get("paths.data_config", "") or "")
        try:
            gate = self._model_library_callable("run_operation_gate_check", run_operation_gate_check)(
                "model_publish",
                project_root=self._project_root,
                model_path=record.relative_path,
                dataset_path=dataset_path,
            )
            if not gate.allowed:
                self._detail_text.setPlainText(
                    "\n".join(
                        [
                            "模型发布门禁未通过",
                            "",
                            *[f"- {item}" for item in gate.issues],
                            "",
                            "修复建议：",
                            *[f"- {item}" for item in gate.suggestions],
                            "",
                            f"检查报告：{gate.report_path}",
                        ]
                    )
                )
                ToastNotification.show_message("模型发布门禁未通过，请先完成健康修复、备份或验证", level="WARN")
                return
            release = self._model_library_callable("publish_model_gray_release", publish_model_gray_release)(
                record.relative_path,
                config=self._config,
                dataset_path=dataset_path,
                project_root=self._project_root,
                operator=approver,
                approved_by=approver,
                note=release_note or "模型库手动灰度发布",
            )
        except Exception as exc:
            logger.exception("灰度发布模型失败")
            ToastNotification.show_message(f"灰度发布失败：{exc}", level="ERROR")
            return

        self._refresh_models(show_toast=False, preferred_path=record.relative_path)
        if hasattr(self, "_release_status_lbl"):
            rollback_text = "可回滚" if release.previous_model_path else "已无可回滚版本"
            self._release_status_lbl.setText(
                f"最近发布: {record.name} | {release.released_at} | {rollback_text} | "
                f"审批:{release.approved_by or '系统'} 签名:{release.release_signature or '-'}"
            )
        self._detail_text.setPlainText(
            "\n".join(
                [
                    "模型灰度发布已完成",
                    "",
                    f"发布模型: {record.name}",
                    f"当前数据集: {dataset_path or '-'}",
                    f"审批人: {release.approved_by}",
                    f"发布签名: {release.release_signature}",
                    f"发布备注: {release.note or '-'}",
                    f"发布时间: {release.released_at}",
                    f"回滚目标: {release.previous_model_path or '无'}",
                ]
            )
        )
        ToastNotification.show_message(f"已将 {record.name} 灰度发布到生产默认模型", level="OK")
        self.prediction_default_changed.emit(record.relative_path)

    def _on_rollback_gray_release(self) -> None:
        try:
            reason = self._rollback_reason_edit.text().strip() if hasattr(self, "_rollback_reason_edit") else ""
            release = self._model_library_callable("rollback_latest_gray_release", rollback_latest_gray_release)(
                config=self._config,
                project_root=self._project_root,
                note=reason or "模型库一键回滚",
                reason=reason or "模型库一键回滚",
            )
        except Exception as exc:
            ToastNotification.show_message(f"回滚失败：{exc}", level="WARN")
            return

        self._refresh_models(show_toast=False, preferred_path=release.previous_model_path or None)
        self._detail_text.setPlainText(
            "\n".join(
                [
                    "模型一键回滚已完成",
                    "",
                    f"已回滚到: {release.previous_model_path or '-'}",
                    f"触发回滚的发布模型: {release.model_path}",
                    f"回滚原因: {release.rollback_reason or release.rollback_note or '-'}",
                    f"回滚时间: {release.rolled_back_at or '-'}",
                ]
            )
        )
        ToastNotification.show_message("已回滚到上一个稳定版本", level="OK")
        if release.previous_model_path:
            self.prediction_default_changed.emit(release.previous_model_path)

    def _on_delete_selected(self) -> None:
        record = self._selected_model()
        if record is None:
            ToastNotification.show_message("请先选择一个模型", level="INFO")
            return
        if record.is_current_prediction or record.is_current_training:
            ToastNotification.show_message("当前默认模型不可删除，请先切换默认模型", level="WARN")
            return

        reply = QMessageBox.question(
            self,
            "删除模型",
            f"确认删除模型 {record.name} 吗？\n该文件将从 yolov8/weights 中移除。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        gate = self._model_library_callable("run_operation_gate_check", run_operation_gate_check)(
            "model_delete",
            project_root=self._project_root,
            model_path=record.relative_path,
        )
        if not gate.allowed:
            self._detail_text.setPlainText(
                "\n".join(["模型删除门禁未通过", "", *[f"- {item}" for item in gate.issues]])
            )
            ToastNotification.show_message("模型删除门禁未通过", level="WARN")
            return

        try:
            deleted_rel_path = self._model_library_callable("delete_unified_model", delete_unified_model)(
                record.relative_path,
                config=self._config,
                project_root=self._project_root,
            )
        except Exception as exc:
            logger.exception("删除模型失败")
            ToastNotification.show_message(f"删除模型失败：{exc}", level="ERROR")
            return

        self._refresh_models(show_toast=False)
        ToastNotification.show_message(f"已删除模型 {record.name}", level="OK")
        self.model_assets_updated.emit([deleted_rel_path])


__all__ = ["ModelLibraryReleaseActionMixin"]
