#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""部署页面。"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from PySide6.QtGui import QColor
from PySide6.QtWidgets import QListWidgetItem
from PySide6.QtWidgets import QFileDialog, QWidget

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.utils.open_path import open_path
from yolov8.gui.widgets.background_thread_lifecycle import (
    delete_thread_later,
    shutdown_thread_attributes,
    thread_is_running,
)
from yolov8.gui.widgets.deploy_page_helpers import (
    _DeployOpsThread,
    _DeployThread,
    _FieldPackageThread,
    _MidasExportThread,
    _TRTTuneThread,
)
from yolov8.gui.widgets.deploy_page_sections import install_deploy_page_sections
from yolov8.gui.widgets.gui_defaults import get_gui_int_default
from yolov8.gui.widgets.operation_status import (
    STATUS_ERROR,
    STATUS_RUNNING,
    STATUS_SUCCESS,
    STATUS_WARNING,
    set_status_label,
)
from yolov8.gui.widgets.toast_notification import ToastNotification
logger = logging.getLogger(__name__)

_DEPLOY_TASK_ATTRIBUTES = (
    "_deploy_thread",
    "_trt_thread",
    "_midas_thread",
    "_field_package_thread",
    "_ops_thread",
)

_OPS_BUTTON_SPECS = {
    "upgrade_assistant": (
        "_btn_upgrade",
        "执行升级助手",
        "取消升级检查",
        "升级助手检查",
    ),
    "site_backup": (
        "_btn_site_backup",
        "创建站点备份",
        "取消站点备份",
        "站点备份",
    ),
    "site_verify": (
        "_btn_verify_restore",
        "校验备份",
        "取消备份校验",
        "备份校验",
    ),
    "site_preview": (
        "_btn_preview_restore",
        "预览恢复",
        "取消恢复预览",
        "恢复预览",
    ),
    "site_restore": (
        "_btn_site_restore",
        "恢复站点配置",
        "取消站点恢复",
        "站点恢复",
    ),
}


_CHECK_PREFIX_BY_LEVEL = {
    "ok": "[OK]",
    "warn": "[WARN]",
    "error": "[ERROR]",
    "fix": "[FIX]",
    "info": "[INFO]",
}

_CHECK_COLOR_BY_LEVEL = {
    "ok": QColor("#10B981"),
    "warn": QColor("#F59E0B"),
    "error": QColor("#EF4444"),
    "fix": QColor("#38BDF8"),
    "info": QColor("#9CA3AF"),
}


def _deploy_page_default_int(key: str) -> int:
    return get_gui_int_default(f"deploy_page.{key}")


def _deploy_page_preview(text: object, max_chars_key: str) -> str:
    value = str(text)
    max_chars = max(1, _deploy_page_default_int(max_chars_key))
    if len(value) <= max_chars:
        return value
    return f"{value[:max_chars]}..."


def _deploy_page_duration_name(level: str) -> str:
    return {
        "OK": "success",
        "ERROR": "error",
        "WARN": "warning",
        "INFO": "info",
    }.get(str(level).upper(), "info")


def _show_deploy_toast(message: str, level: str, duration_name: str | None = None) -> None:
    ToastNotification.show_message(
        message,
        level=level,
        duration_ms=_deploy_page_default_int(
            f"toast_{duration_name or _deploy_page_duration_name(level)}_duration_ms"
        ),
    )


def _show_deploy_error_toast(prefix: str, error: object) -> None:
    _show_deploy_toast(
        f"{prefix}: {_deploy_page_preview(error, 'toast_error_message_max_chars')}",
        "ERROR",
    )


class DeployPage(QWidget):
    """用于部署打包与 TensorRT 调优的页面。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._config = GUIConfigManager()
        self._deploy_thread: Optional[_DeployThread] = None
        self._trt_thread: Optional[_TRTTuneThread] = None
        self._midas_thread: Optional[_MidasExportThread] = None
        self._field_package_thread: Optional[_FieldPackageThread] = None
        self._ops_thread: Optional[_DeployOpsThread] = None
        self._model_path = ""
        self._test_image = ""
        self._upgrade_package_dir = ""
        self._restore_backup_dir = ""
        self._deployed_package_path = ""
        self._last_deploy_verification: dict | None = None
        self._build_ui()

    def _open_ensemble_sandbox(self) -> None:
        try:
            from yolov8.gui.dialogs.ensemble_dialog import HybridEnsembleDialog

            dialog = HybridEnsembleDialog(self)
            dialog.exec()
        except Exception as exc:
            _show_deploy_error_toast("打开混合集成沙盒失败", exc)

    def _choose_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择模型权重文件",
            "",
            "权重文件 (*.pt)",
        )
        if path:
            self._model_path = path
            self._model_lbl.setText(Path(path).name)

    def _choose_test_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择测试图片",
            "",
            "图片文件 (*.png *.jpg *.jpeg *.bmp)",
        )
        if path:
            self._test_image = path
            self._test_img_lbl.setText(Path(path).name)

    def _choose_upgrade_package(self) -> None:
        path = QFileDialog.getExistingDirectory(
            self,
            "选择现场交付包目录",
            self._upgrade_package_dir or "",
        )
        if path:
            self._upgrade_package_dir = path
            self._upgrade_pkg_lbl.setText(Path(path).name)

    def _choose_restore_backup(self) -> None:
        path = QFileDialog.getExistingDirectory(
            self,
            "选择站点备份目录",
            "",
        )
        if path:
            self._restore_backup_dir = path
            if hasattr(self, "_restore_backup_lbl"):
                self._restore_backup_lbl.setText(Path(path).name)

    def _append_deploy_log(self, line: str) -> None:
        self._deploy_log.append(line)
        self._deploy_log.verticalScrollBar().setValue(
            self._deploy_log.verticalScrollBar().maximum()
        )

    def _append_upgrade_log(self, line: str) -> None:
        if hasattr(self, "_upgrade_log"):
            self._upgrade_log.append(line)
            self._upgrade_log.verticalScrollBar().setValue(
                self._upgrade_log.verticalScrollBar().maximum()
            )

    def _clear_deploy_verification_checks(self) -> None:
        if hasattr(self, "_deploy_verification_list"):
            self._deploy_verification_list.clear()
            self._deploy_verification_list.setVisible(False)

    def _render_deploy_verification_checks(self, checks: list[dict]) -> None:
        if not hasattr(self, "_deploy_verification_list"):
            return
        self._deploy_verification_list.clear()
        for raw_check in checks or []:
            if not isinstance(raw_check, dict):
                continue
            level = str(raw_check.get("level") or "info").lower()
            message = str(raw_check.get("message") or "").strip()
            if not message:
                continue
            prefix = _CHECK_PREFIX_BY_LEVEL.get(level, _CHECK_PREFIX_BY_LEVEL["info"])
            if not message.startswith("["):
                message = f"{prefix} {message}"
            item = QListWidgetItem(message)
            item.setForeground(_CHECK_COLOR_BY_LEVEL.get(level, _CHECK_COLOR_BY_LEVEL["info"]))
            item.setToolTip(message)
            self._deploy_verification_list.addItem(item)
        self._deploy_verification_list.setVisible(self._deploy_verification_list.count() > 0)

    def _request_running_task_cancel(
        self,
        thread_attr: str,
        button,
        cancelling_text: str,
        task_name: str,
    ) -> bool:
        thread = getattr(self, thread_attr, None)
        if not thread_is_running(thread):
            return False
        thread.request_stop()
        button.setEnabled(False)
        button.setText(cancelling_text)
        _show_deploy_toast(f"正在取消{task_name}...", "INFO")
        return True

    def _other_deploy_task_is_running(self, current_attr: str) -> bool:
        return any(
            attr != current_attr
            and thread_is_running(getattr(self, attr, None))
            for attr in _DEPLOY_TASK_ATTRIBUTES
        )

    def _guard_other_deploy_task(self, current_attr: str) -> bool:
        if not self._other_deploy_task_is_running(current_attr):
            return False
        _show_deploy_toast("请先结束当前正在运行的部署任务。", "WARN")
        return True

    def _on_deploy_error(self, error: str) -> None:
        self._deployed_package_path = ""
        self._btn_open_deploy_package.setEnabled(False)
        if self._last_deploy_verification is None:
            self._clear_deploy_verification_checks()
        self._deploy_result_lbl.setText(f"Deployment failed: {error}")
        set_status_label(
            self._deploy_status_lbl,
            f"Failed: {error}",
            STATUS_ERROR,
        )
        self._append_deploy_log(f"[错误] {error}")
        _show_deploy_toast(
            f"部署打包失败: {_deploy_page_preview(error, 'toast_error_message_max_chars')}",
            "ERROR",
        )

    def _on_deploy(self) -> None:
        if self._request_running_task_cancel(
            "_deploy_thread",
            self._btn_deploy,
            "正在取消...",
            "部署打包",
        ):
            return
        if self._guard_other_deploy_task("_deploy_thread"):
            return

        self._deploy_log.clear()
        self._deploy_result_lbl.setText("")
        self._deployed_package_path = ""
        self._last_deploy_verification = None
        self._btn_open_deploy_package.setEnabled(False)
        self._clear_deploy_verification_checks()
        set_status_label(
            self._deploy_status_lbl,
            "Running: creating deployment package...",
            STATUS_RUNNING,
        )
        self._btn_deploy.setEnabled(True)
        self._btn_deploy.setText("取消部署")
        self._deploy_progress.setRange(0, 100)
        self._deploy_progress.setValue(0)
        self._deploy_progress.setVisible(True)

        self._deploy_thread = _DeployThread(
            model_path=self._model_path,
            platform=self._platform_combo.currentData() or self._platform_combo.currentText(),
            use_onnx=self._onnx_chk.isChecked(),
            use_trt=self._trt_chk.isChecked(),
            use_fp16=self._fp16_chk.isChecked(),
            run_benchmark=self._bench_chk.isChecked(),
            parent=self,
        )
        self._deploy_thread.log_line.connect(self._append_deploy_log)
        self._deploy_thread.progress_update.connect(self._deploy_progress.setValue)
        self._deploy_thread.finished_ok.connect(self._on_deploy_done)
        self._deploy_thread.verification_ready.connect(self._on_deploy_verification)
        self._deploy_thread.cancelled.connect(self._on_deploy_cancelled)
        self._deploy_thread.error_occurred.connect(self._on_deploy_error)
        self._deploy_thread.finished.connect(self._on_deploy_finished)
        self._deploy_thread.start()
        _show_deploy_toast("部署打包已开始。", "INFO", "start")

    def _on_deploy_done(self, path: str, size_mb: float) -> None:
        self._deployed_package_path = path
        self._deploy_result_lbl.setText(f"部署包: {path} ({size_mb:.2f} MB)")
        self._btn_open_deploy_package.setEnabled(bool(path))
        if self._last_deploy_verification is None:
            set_status_label(
                self._deploy_status_lbl,
                f"Ready: deployment package created ({size_mb:.2f} MB)",
                STATUS_SUCCESS,
            )
            _show_deploy_toast(
                f"部署包已生成 ({size_mb:.2f} MB)",
                "OK",
            )

    def _on_deploy_cancelled(self, retained_path: str = "") -> None:
        if retained_path:
            self._deployed_package_path = retained_path
            self._btn_open_deploy_package.setEnabled(True)
            self._deploy_result_lbl.setText(f"部署包: {retained_path}")
            message = "取消请求到达时部署已完成，交付包已保留"
        else:
            self._deployed_package_path = ""
            self._btn_open_deploy_package.setEnabled(False)
            self._deploy_result_lbl.setText("部署打包已取消")
            message = "部署打包已取消，子进程和暂存文件已清理"
        if not retained_path:
            self._last_deploy_verification = None
        set_status_label(self._deploy_status_lbl, message, STATUS_WARNING)
        self._append_deploy_log(f"[提示] {message}")

    def _on_open_deploy_package(self) -> None:
        if not self._deployed_package_path:
            message = "暂无可打开的部署包，请先完成一次部署打包。"
            set_status_label(self._deploy_status_lbl, message, STATUS_WARNING)
            _show_deploy_toast(message, "WARN")
            return
        package_path = Path(self._deployed_package_path)
        try:
            open_path(package_path, select=package_path.is_file())
            set_status_label(
                self._deploy_status_lbl,
                f"Opened: {package_path}",
                STATUS_SUCCESS,
            )
            _show_deploy_toast("已打开部署包目录", "OK")
        except Exception as exc:
            logger.exception("[DeployPage] open deployment package failed")
            message = f"打开部署包失败：{exc}"
            set_status_label(self._deploy_status_lbl, message, STATUS_ERROR)
            _show_deploy_toast(message, "ERROR")

    def _on_deploy_verification(self, result: dict) -> None:
        self._last_deploy_verification = dict(result)
        status = str(result.get("status") or "failed")
        summary = str(result.get("summary") or "Deployment package verification failed")
        output = str(result.get("output") or "").strip()
        script = str(result.get("script") or "")
        checks = result.get("checks") if isinstance(result.get("checks"), list) else []
        self._render_deploy_verification_checks(checks)

        self._append_deploy_log("")
        self._append_deploy_log("Deployment package verification:")
        if script:
            self._append_deploy_log(f"Verifier: {script}")
        if output:
            for line in output.splitlines():
                self._append_deploy_log(line)
        else:
            self._append_deploy_log(summary)

        if status == "success":
            set_status_label(
                self._deploy_status_lbl,
                f"Verified: {summary}",
                STATUS_SUCCESS,
            )
            _show_deploy_toast("部署包自检通过", "OK")
            return

        set_status_label(
            self._deploy_status_lbl,
            f"Verification failed: {summary}",
            STATUS_ERROR,
        )
        _show_deploy_toast(
            f"部署包自检失败: {_deploy_page_preview(summary, 'toast_error_message_max_chars')}",
            "ERROR",
        )

    def _start_deploy_ops_task(
        self,
        kind: str,
        parameters: dict,
    ) -> None:
        button_attr, _idle_text, cancel_text, task_name = _OPS_BUTTON_SPECS[kind]
        button = getattr(self, button_attr)
        running = self._ops_thread
        if thread_is_running(running):
            if getattr(running, "_job_kind", "") == kind:
                self._request_running_task_cancel(
                    "_ops_thread",
                    button,
                    "正在取消...",
                    task_name,
                )
            else:
                _show_deploy_toast("请先结束当前站点操作。", "WARN")
            return
        if self._guard_other_deploy_task("_ops_thread"):
            return

        self._upgrade_log.clear()
        self._upgrade_result_lbl.setText(f"{task_name}正在运行...")
        self._upgrade_progress.setValue(0)
        self._upgrade_progress.setVisible(True)
        for candidate, spec in _OPS_BUTTON_SPECS.items():
            candidate_button = getattr(self, spec[0])
            candidate_button.setEnabled(candidate == kind)
            candidate_button.setText(cancel_text if candidate == kind else spec[1])
        self._btn_choose_restore.setEnabled(False)
        for checkbox in (
            self._restore_config_chk,
            self._restore_ops_chk,
            self._restore_weights_chk,
        ):
            checkbox.setEnabled(False)

        self._ops_thread = _DeployOpsThread(kind, parameters, parent=self)
        self._ops_thread.log_line.connect(self._append_upgrade_log)
        self._ops_thread.progress_update.connect(self._on_deploy_ops_progress)
        self._ops_thread.finished_ok.connect(self._on_deploy_ops_done)
        self._ops_thread.cancelled.connect(self._on_deploy_ops_cancelled)
        self._ops_thread.error_occurred.connect(self._on_deploy_ops_error)
        self._ops_thread.finished.connect(self._on_deploy_ops_finished)
        self._ops_thread.start()
        _show_deploy_toast(f"{task_name}已开始", "INFO", "start")

    def _on_deploy_ops_progress(self, value: int, message: str) -> None:
        self._upgrade_progress.setValue(value)
        if message.strip():
            self._append_upgrade_log(f"[{value}%] {message}")

    def _on_run_upgrade_assistant(self) -> None:
        self._start_deploy_ops_task(
            "upgrade_assistant",
            {
                "package_dir": self._upgrade_package_dir,
                "current_model_path": self._model_path,
            },
        )

    def _on_create_site_backup(self) -> None:
        self._start_deploy_ops_task(
            "site_backup",
            {
                "include_weights": self._config.get(
                    "deployment.site_backup.include_weights_default",
                    None,
                ),
                "note": "部署页手动站点备份",
            },
        )

    def _selected_restore_modules(self) -> list[str]:
        modules: list[str] = []
        if getattr(self, "_restore_config_chk", None) is None or self._restore_config_chk.isChecked():
            modules.append("config")
        if getattr(self, "_restore_ops_chk", None) is None or self._restore_ops_chk.isChecked():
            modules.append("ops")
        if getattr(self, "_restore_weights_chk", None) is None or self._restore_weights_chk.isChecked():
            modules.append("weights")
        return modules

    def _on_verify_site_backup(self) -> None:
        backup_dir = getattr(self, "_restore_backup_dir", "")
        if not backup_dir:
            _show_deploy_toast("请先选择站点备份目录", "WARN")
            return
        self._start_deploy_ops_task(
            "site_verify",
            {"backup_dir": backup_dir},
        )

    def _on_preview_site_restore(self) -> None:
        backup_dir = getattr(self, "_restore_backup_dir", "")
        if not backup_dir:
            _show_deploy_toast("请先选择站点备份目录", "WARN")
            return
        self._start_deploy_ops_task(
            "site_preview",
            {"backup_dir": backup_dir},
        )

    def _on_restore_site_backup(self) -> None:
        backup_dir = getattr(self, "_restore_backup_dir", "")
        if not backup_dir:
            _show_deploy_toast("请先选择站点备份目录", "WARN")
            return
        modules = self._selected_restore_modules()
        if not modules:
            _show_deploy_toast("请至少选择一个恢复模块", "WARN")
            return
        self._start_deploy_ops_task(
            "site_restore",
            {
                "backup_dir": backup_dir,
                "restore_modules": modules,
            },
        )

    def _render_upgrade_assistant_result(self, result, *, notify: bool) -> None:
        self._upgrade_package_dir = str(result.package_dir)
        self._upgrade_pkg_lbl.setText(Path(result.package_dir).name)
        readiness = "可执行升级" if result.is_ready else "建议先修复环境差异"
        model_name = Path(result.package_model).name if result.package_model else "未知"
        self._upgrade_result_lbl.setText(
            f"{readiness} | 交付包模型: {model_name}"
        )
        self._append_upgrade_log(f"检查时间: {result.checked_at}")
        self._append_upgrade_log(f"交付包目录: {result.package_dir}")
        self._append_upgrade_log(f"清单文件: {result.manifest_path or '-'}")
        self._append_upgrade_log(
            f"当前默认模型: {result.current_default_model or '-'}"
        )
        if result.config_diff:
            self._append_upgrade_log("\n配置差异:")
            for item in result.config_diff:
                self._append_upgrade_log(f"- {item}")
        if result.issues:
            self._append_upgrade_log("\n发现的问题:")
            for item in result.issues:
                self._append_upgrade_log(f"- {item}")
        if result.suggestions:
            self._append_upgrade_log("\n中文修复建议:")
            for item in result.suggestions:
                self._append_upgrade_log(f"- {item}")
        if result.report_path:
            self._append_upgrade_log(f"\n报告文件: {result.report_path}")
        if notify:
            _show_deploy_toast("现场部署升级助手已完成检查", "OK")

    def _render_site_backup_result(self, record, *, notify: bool) -> None:
        self._restore_backup_dir = str(record.backup_dir)
        self._restore_backup_lbl.setText(Path(record.backup_dir).name)
        self._append_upgrade_log(f"站点备份已创建: {record.backup_dir}")
        self._append_upgrade_log(f"压缩包: {record.zip_path}")
        self._append_upgrade_log(f"签名: {record.signature or '-'}")
        size_mb = record.total_bytes / (1024 * 1024)
        self._append_upgrade_log(
            f"文件数: {record.file_count} | 大小: {size_mb:.2f} MB"
        )
        ops_files = ", ".join(record.ops_files) if record.ops_files else "暂无"
        self._append_upgrade_log(f"已备份运维文件: {ops_files}")
        self._upgrade_result_lbl.setText(f"站点备份已创建：{record.backup_id}")
        if notify:
            _show_deploy_toast("站点级配置备份已完成", "OK")

    def _render_site_verify_result(self, result: dict, *, notify: bool) -> None:
        ok = bool(result.get("ok"))
        self._append_upgrade_log("站点备份完整性校验")
        self._append_upgrade_log(f"结果: {'通过' if ok else '未通过'}")
        self._append_upgrade_log(f"签名: {result.get('signature', '-') or '-'}")
        self._append_upgrade_log(f"文件数: {result.get('file_count', 0)}")
        for issue in result.get("issues", []) or ["暂无异常"]:
            self._append_upgrade_log(f"- {issue}")
        self._upgrade_result_lbl.setText(
            "站点备份校验通过" if ok else "站点备份校验未通过"
        )
        if notify:
            _show_deploy_toast("备份完整性校验已完成", "OK" if ok else "WARN")

    def _render_site_preview_result(self, preview, *, notify: bool) -> None:
        self._append_upgrade_log("站点恢复防误预览")
        self._append_upgrade_log(f"备份: {preview.backup_id}")
        integrity = "通过" if preview.integrity_ok else "未通过"
        self._append_upgrade_log(f"完整性: {integrity}")
        self._append_upgrade_log(f"签名: {preview.signature or '-'}")
        available = "、".join(preview.available_modules) or "暂无"
        selected = "、".join(self._selected_restore_modules()) or "未选择"
        self._append_upgrade_log(f"可恢复模块: {available}")
        self._append_upgrade_log(f"即将恢复: {selected}")
        for item in preview.restorable_items:
            self._append_upgrade_log(f"- {item}")
        for issue in preview.issues:
            self._append_upgrade_log(f"[提醒] {issue}")
        self._upgrade_result_lbl.setText("站点恢复预览已生成")
        if notify:
            level = "OK" if preview.integrity_ok else "WARN"
            _show_deploy_toast("站点恢复预览已生成", level)

    def _render_site_restore_result(self, payload: dict, *, notify: bool) -> None:
        if payload.get("status") == "blocked":
            gate = payload.get("gate", {})
            self._append_upgrade_log("站点恢复门禁未通过")
            for item in gate.get("issues", []):
                self._append_upgrade_log(f"[阻断] {item}")
            for item in gate.get("suggestions", []):
                self._append_upgrade_log(f"[建议] {item}")
            self._upgrade_result_lbl.setText("站点恢复已被门禁阻止")
            if notify:
                _show_deploy_toast(
                    "站点恢复门禁未通过，请先处理健康异常或备份问题",
                    "WARN",
                )
            return
        result = payload.get("result", {})
        restored = result.get("restored", [])
        self._append_upgrade_log(
            f"站点恢复完成: {result.get('backup_id', '')}"
        )
        self._append_upgrade_log(
            f"恢复模块: {'、'.join(result.get('modules', []))}"
        )
        self._append_upgrade_log(f"签名: {result.get('signature', '-') or '-'}")
        for item in restored:
            self._append_upgrade_log(f"- 已恢复 {item}")
        self._upgrade_result_lbl.setText(f"站点恢复完成：{len(restored)} 项")
        if notify:
            _show_deploy_toast("站点级配置已恢复", "OK")

    def _render_deploy_ops_result(
        self,
        kind: str,
        result,
        *,
        notify: bool,
    ) -> None:
        if kind == "upgrade_assistant":
            self._render_upgrade_assistant_result(result, notify=notify)
        elif kind == "site_backup":
            self._render_site_backup_result(result, notify=notify)
        elif kind == "site_verify":
            self._render_site_verify_result(result, notify=notify)
        elif kind == "site_preview":
            self._render_site_preview_result(result, notify=notify)
        elif kind == "site_restore":
            self._render_site_restore_result(result, notify=notify)

    def _on_deploy_ops_done(self, kind: str, result) -> None:
        self._render_deploy_ops_result(kind, result, notify=True)

    def _on_deploy_ops_cancelled(self, kind: str, result) -> None:
        task_name = _OPS_BUTTON_SPECS[kind][3]
        if result is not None:
            self._render_deploy_ops_result(kind, result, notify=False)
            message = f"取消请求到达时{task_name}已完成，结果已保留"
        else:
            self._upgrade_result_lbl.setText(f"{task_name}已取消")
            message = f"{task_name}已取消，子进程和暂存文件已清理"
        self._append_upgrade_log(f"[提示] {message}")
        _show_deploy_toast(message, "WARN")

    def _on_deploy_ops_error(self, kind: str, error: str) -> None:
        task_name = _OPS_BUTTON_SPECS[kind][3]
        self._upgrade_result_lbl.setText(f"{task_name}失败")
        self._append_upgrade_log(f"[错误] {task_name}失败: {error}")
        _show_deploy_error_toast(f"{task_name}失败", error)

    def _on_deploy_ops_finished(self) -> None:
        self._upgrade_progress.setVisible(False)
        self._btn_choose_restore.setEnabled(True)
        for checkbox in (
            self._restore_config_chk,
            self._restore_ops_chk,
            self._restore_weights_chk,
        ):
            checkbox.setEnabled(True)
        for spec in _OPS_BUTTON_SPECS.values():
            button = getattr(self, spec[0])
            button.setEnabled(True)
            button.setText(spec[1])
        self._release_finished_thread("_ops_thread")

    def _on_deploy_finished(self) -> None:
        self._release_finished_thread("_deploy_thread")
        self._btn_deploy.setEnabled(True)
        self._btn_deploy.setText("开始部署")
        self._deploy_progress.setVisible(False)

    def _on_field_package(self) -> None:
        if self._request_running_task_cancel(
            "_field_package_thread",
            self._btn_field_package,
            "正在取消...",
            "现场交付包生成",
        ):
            return
        if self._guard_other_deploy_task("_field_package_thread"):
            return
        if not self._model_path and not self._resolve_default_model_path():
            return

        self._deploy_log.clear()
        self._deploy_result_lbl.setText("")
        self._btn_field_package.setEnabled(True)
        self._btn_field_package.setText("取消生成")
        self._deploy_progress.setVisible(True)
        self._deploy_progress.setValue(0)

        self._field_package_thread = _FieldPackageThread(self._model_path, parent=self)
        self._field_package_thread.log_line.connect(self._append_deploy_log)
        self._field_package_thread.progress_update.connect(
            self._deploy_progress.setValue
        )
        self._field_package_thread.finished_ok.connect(self._on_field_package_done)
        self._field_package_thread.cancelled.connect(
            lambda: self._append_deploy_log("[提示] 现场交付包生成已取消")
        )
        self._field_package_thread.error_occurred.connect(self._on_field_package_error)
        self._field_package_thread.finished.connect(
            lambda: (
                self._btn_field_package.setEnabled(True),
                self._btn_field_package.setText("生成现场交付包"),
                self._deploy_progress.setVisible(False),
                self._release_finished_thread("_field_package_thread"),
            )
        )
        self._field_package_thread.start()
        _show_deploy_toast("现场交付包生成已开始", "INFO", "start")

    def _on_field_package_done(self, package) -> None:
        self._deploy_result_lbl.setText(
            f"现场交付包: {package.package_dir}"
            + (f" | ZIP: {package.zip_path}" if getattr(package, "zip_path", "") else "")
        )
        _show_deploy_toast("现场交付包已生成，可直接用于换机部署", "OK")

    def _on_field_package_error(self, error: str) -> None:
        self._append_deploy_log(f"[错误] {error}")
        _show_deploy_toast(
            f"现场交付包生成失败: {_deploy_page_preview(error, 'toast_error_message_max_chars')}",
            "ERROR",
        )

    def _on_export_midas(self) -> None:
        if self._request_running_task_cancel(
            "_midas_thread",
            self._btn_midas,
            "正在取消...",
            "MiDaS 导出",
        ):
            return
        if self._guard_other_deploy_task("_midas_thread"):
            return

        self._deploy_log.clear()
        self._deploy_result_lbl.setText("")
        self._btn_midas.setEnabled(True)
        self._btn_midas.setText("取消 MiDaS 导出")
        self._deploy_progress.setVisible(True)
        self._deploy_progress.setValue(0)

        self._midas_thread = _MidasExportThread(parent=self)
        self._midas_thread.log_line.connect(self._deploy_log.append)
        self._midas_thread.progress_update.connect(self._deploy_progress.setValue)
        self._midas_thread.finished_ok.connect(
            lambda: _show_deploy_toast(
                "MiDaS 导出已完成。",
                "OK",
            )
        )
        self._midas_thread.cancelled.connect(
            lambda: _show_deploy_toast("MiDaS 导出已取消。", "WARN")
        )
        self._midas_thread.error_occurred.connect(
            lambda error: _show_deploy_error_toast("MiDaS 导出失败", error)
        )
        self._midas_thread.finished.connect(
            lambda: (
                self._btn_midas.setEnabled(True),
                self._btn_midas.setText("导出 MiDaS 深度模型"),
                self._deploy_progress.setVisible(False),
                self._release_finished_thread("_midas_thread"),
            )
        )
        self._midas_thread.start()
        _show_deploy_toast("MiDaS 导出已开始。", "INFO", "start")

    def _resolve_default_model_path(self) -> bool:
        try:
            from yolov8.utils.common.path import get_path_helper

            self._model_path = str(
                get_path_helper()._resolve_path(
                    self._config.get_model_path()
                )
            )
            self._model_lbl.setText(Path(self._model_path).name)
            return True
        except Exception:
            _show_deploy_toast(
                "请先选择模型权重文件。",
                "WARN",
            )
            return False

    def _on_trt_error(self, error: str) -> None:
        self._trt_log.append(f"[错误] {error}")
        _show_deploy_toast(
            f"TRT 调优失败: {_deploy_page_preview(error, 'toast_error_message_max_chars')}",
            "ERROR",
        )

    def _on_trt_tune(self) -> None:
        if self._request_running_task_cancel(
            "_trt_thread",
            self._btn_trt,
            "正在取消...",
            "TRT 调优",
        ):
            return
        if self._guard_other_deploy_task("_trt_thread"):
            return

        if not self._model_path and not self._resolve_default_model_path():
            return

        if not self._test_image:
            _show_deploy_toast(
                "请先选择测试图片。",
                "WARN",
            )
            return

        precisions = []
        if self._fp32_chk.isChecked():
            precisions.append("fp32")
        if self._fp16_chk2.isChecked():
            precisions.append("fp16")
        if not precisions:
            precisions = ["fp16"]

        self._trt_log.clear()
        self._trt_result_lbl.setText("")
        self._btn_trt.setEnabled(True)
        self._btn_trt.setText("取消 TRT 调优")

        self._trt_thread = _TRTTuneThread(
            model_path=self._model_path,
            test_image=self._test_image,
            precisions=precisions,
            num_runs=self._runs_spin.value(),
            parent=self,
        )
        self._trt_thread.log_line.connect(self._trt_log.append)
        self._trt_thread.finished_ok.connect(self._on_trt_done)
        self._trt_thread.cancelled.connect(
            lambda: _show_deploy_toast("TRT 调优已取消。", "WARN")
        )
        self._trt_thread.error_occurred.connect(self._on_trt_error)
        self._trt_thread.finished.connect(
            lambda: (
                self._btn_trt.setEnabled(True),
                self._btn_trt.setText("开始 TRT 调优"),
                self._release_finished_thread("_trt_thread"),
            )
        )
        self._trt_thread.start()
        _show_deploy_toast("TRT 调优已开始。", "INFO", "start")

    def _on_trt_done(self, best: dict) -> None:
        summary = (
            f"最佳配置: {best.get('precision', '')} / "
            f"{best.get('workspace_gb', '')} GB | "
            f"{best.get('fps', 0):.1f} FPS | "
            f"延迟: {best.get('avg_latency_ms', 0):.2f} ms | "
            f"引擎大小: {best.get('engine_size_mb', 0):.1f} MB"
        )
        self._trt_result_lbl.setText(summary)
        _show_deploy_toast("TRT 调优完成。", "OK")

    def _release_finished_thread(self, attr_name: str) -> None:
        thread = self.sender()
        if thread is None or getattr(self, attr_name, None) is not thread:
            return
        setattr(self, attr_name, None)
        delete_thread_later(thread)

    def shutdown_background_tasks(self, timeout_ms: int | None = None) -> bool:
        attr_names = (
            *_DEPLOY_TASK_ATTRIBUTES,
        )
        if not any(thread_is_running(getattr(self, name, None)) for name in attr_names):
            return shutdown_thread_attributes(self, attr_names, 0)
        if timeout_ms is None:
            timeout_ms = _deploy_page_default_int(
                "background_thread_shutdown_timeout_ms"
            )
        return shutdown_thread_attributes(
            self,
            attr_names,
            timeout_ms,
        )

    def closeEvent(self, event) -> None:
        if not self.shutdown_background_tasks():
            event.ignore()
            return
        super().closeEvent(event)


install_deploy_page_sections(DeployPage)


__all__ = ["DeployPage"]
