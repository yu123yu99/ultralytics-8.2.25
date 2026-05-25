"""Import, cleanup, metadata, and marketplace actions for the model library page."""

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




class ModelLibraryImportActionMixin:
    """Import, cleanup, metadata, and marketplace actions for the model library page."""

    def _open_model_dir(self) -> None:
        model_dir = self._model_library_callable("resolve_unified_model_dir", resolve_unified_model_dir)(self._project_root, create=True)
        if QDesktopServices.openUrl(QUrl.fromLocalFile(str(model_dir))):
            ToastNotification.show_message("已打开统一模型目录", level="OK")
        else:
            ToastNotification.show_message("打开统一模型目录失败", level="WARN")

    def _on_open_model_marketplace(self) -> None:
        dialog = DialogFactory.create_dialog("model_marketplace", parent=self)
        if dialog is None:
            ToastNotification.show_message("模型市场暂不可用", level="WARN")
            return
        try:
            dialog.exec()
        except Exception as exc:
            logger.warning("模型市场执行失败: %s", exc)
            ToastNotification.show_message(f"模型市场打开失败: {exc}", level="ERROR")

    def _set_import_action_state(self, running: bool) -> None:
        if hasattr(self, "_import_btn"):
            self._import_btn.setEnabled(not running)
            self._import_btn.setText("导入中..." if running else "导入历史训练模型")
        if hasattr(self, "_cleanup_btn"):
            self._cleanup_btn.setEnabled(
                not running and any(item.source_kind == "archived_training" for item in self._all_models)
            )

    def _on_import_historical_models(self) -> None:
        if self._archive_thread and self._archive_thread.isRunning():
            ToastNotification.show_message("历史训练模型正在导入中，请稍候", level="INFO")
            return

        self._set_import_action_state(True)
        self._status_lbl.setText("正在扫描 runs 目录并导入历史训练模型...")
        thread_cls = self._model_library_callable("ArchiveHistoricalModelsThread", ArchiveHistoricalModelsThread)
        archive_func = self._model_library_callable(
            "archive_historical_training_models",
            archive_historical_training_models,
        )
        thread = thread_cls(
            self._project_root, self, archive_func=archive_func
        )
        thread.archive_done.connect(self._on_import_historical_models_done)
        thread.archive_failed.connect(self._on_import_historical_models_failed)
        thread.finished.connect(self._on_import_historical_models_finished)
        thread.finished.connect(thread.deleteLater)
        self._archive_thread = thread
        thread.start()

    def _on_import_historical_models_done(self, result) -> None:
        imported_paths = list(getattr(result, "archived_rel_paths", []) or [])
        imported_count = len(imported_paths)
        discovered_runs = int(getattr(result, "discovered_runs", 0) or 0)
        archived_runs = int(getattr(result, "archived_runs", 0) or 0)
        preferred_path = imported_paths[0] if imported_paths else None
        self._refresh_models(show_toast=False, preferred_path=preferred_path)
        if imported_count <= 0:
            self._status_lbl.setText("未发现可导入的历史训练模型")
            ToastNotification.show_message("未发现 runs 目录中的历史训练模型", level="INFO")
            return

        self._status_lbl.setText(
            f"已导入 {imported_count} 个模型文件，来自 {archived_runs}/{discovered_runs} 个训练运行"
        )
        ToastNotification.show_message(
            f"历史训练模型导入完成，共新增 {imported_count} 个模型文件",
            level="OK",
        )
        self.model_assets_updated.emit(imported_paths)

    def _on_import_historical_models_failed(self, message: str) -> None:
        self._status_lbl.setText(f"导入历史训练模型失败：{message}")
        ToastNotification.show_message(f"导入历史训练模型失败：{message}", level="ERROR")

    def _on_import_historical_models_finished(self) -> None:
        self._set_import_action_state(False)
        self._archive_thread = None

    def closeEvent(self, event) -> None:
        """关闭页面前安全处理导入线程，避免 QThread 随页面销毁时仍在运行。"""
        thread = self._archive_thread
        if thread is not None:
            try:
                if thread.isRunning():
                    thread.requestInterruption()
                    if not thread.wait(1500):
                        logger.warning("历史训练模型导入线程仍在运行，已转为后台完成后自动释放。")
                        thread.setParent(None)
                        self._archive_thread = None
                        super().closeEvent(event)
                        return
                thread.deleteLater()
            except RuntimeError as exc:
                logger.debug("历史训练模型导入线程关闭时已失效: %s", exc)
            finally:
                self._archive_thread = None
        super().closeEvent(event)

    def _on_cleanup_old_archives(self) -> None:
        keep_latest = self._cleanup_keep_spin.value() if hasattr(self, "_cleanup_keep_spin") else 5
        cleanup_records = self._model_library_callable("select_archived_model_cleanup_records", select_archived_model_cleanup_records)(
            self._all_models,
            keep_latest_groups=keep_latest,
        )
        if not cleanup_records:
            ToastNotification.show_message(
                "当前没有可清理的旧归档模型，或它们都被默认模型保护了",
                level="INFO",
            )
            return

        cleanup_groups = {
            group.group_key: group
            for group in self._model_library_callable("group_archived_model_records", group_archived_model_records)(self._all_models)
        }
        cleanup_rel_paths = {record.relative_path for record in cleanup_records}
        cleanup_group_keys = [
            group.group_key
            for group in cleanup_groups.values()
            if any(item.relative_path in cleanup_rel_paths for item in group.records)
        ]
        group_count = len(set(cleanup_group_keys))
        reply = QMessageBox.question(
            self,
            "清理旧归档模型",
            (
                f"确认清理 {group_count} 组旧训练归档，共 {len(cleanup_records)} 个模型文件吗？\n"
                f"系统会保留最近 {keep_latest} 组归档，并自动跳过当前默认模型。"
            ),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        deleted_paths: list[str] = []
        failed_records: list[str] = []
        for record in cleanup_records:
            try:
                deleted_rel_path = self._model_library_callable("delete_unified_model", delete_unified_model)(
                    record.relative_path,
                    config=self._config,
                    project_root=self._project_root,
                )
            except Exception as exc:
                logger.warning("批量清理模型失败: %s", exc)
                failed_records.append(record.name)
                continue
            deleted_paths.append(deleted_rel_path)

        if not deleted_paths:
            ToastNotification.show_message("旧归档模型清理失败，请查看日志", level="ERROR")
            return

        self._refresh_models(show_toast=False)
        deleted_rel_paths = set(deleted_paths)
        deleted_group_count = len(
            [
                group.group_key
                for group in cleanup_groups.values()
                if any(item.relative_path in deleted_rel_paths for item in group.records)
            ]
        )
        self._status_lbl.setText(f"已清理 {deleted_group_count} 组旧归档，共删除 {len(deleted_paths)} 个模型文件")
        if failed_records:
            ToastNotification.show_message(
                f"旧归档模型已部分清理，成功 {len(deleted_paths)} 个，失败 {len(failed_records)} 个",
                level="WARN",
            )
        else:
            ToastNotification.show_message(
                f"旧归档模型清理完成，共删除 {len(deleted_paths)} 个模型文件",
                level="OK",
            )
        self.model_assets_updated.emit(deleted_paths)

    def _on_save_metadata(self) -> None:
        record = self._selected_model()
        if record is None:
            ToastNotification.show_message("请先选择一个模型", level="INFO")
            return

        task_type = self._task_type_edit_combo.currentData() or ""
        tags = self._model_library_callable("parse_tags_text", parse_tags_text)(self._tags_edit.text())
        note = self._note_edit.toPlainText().strip()
        try:
            self._model_library_callable("update_model_library_metadata", update_model_library_metadata)(
                record.relative_path,
                task_type=task_type,
                tags=tags,
                note=note,
                project_root=self._project_root,
            )
        except Exception as exc:
            logger.exception("保存模型元信息失败")
            ToastNotification.show_message(f"保存模型标签与备注失败：{exc}", level="ERROR")
            return

        self._refresh_models(show_toast=False, preferred_path=record.relative_path)
        self._status_lbl.setText(f"已更新模型 {record.name} 的任务类型、标签与备注")
        ToastNotification.show_message("模型标签与备注已保存", level="OK")
        self.model_assets_updated.emit([record.relative_path])


__all__ = ["ModelLibraryImportActionMixin"]
