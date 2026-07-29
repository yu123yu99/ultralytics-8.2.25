#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PySide6 dialog for cancellable SFTP dataset synchronization."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
)

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.utils.text_edit import append_plain_text
from yolov8.gui.widgets.background_thread_lifecycle import (
    delete_thread_later,
    request_thread_stop,
    shutdown_thread,
    thread_is_running,
)
from yolov8.gui.widgets.control_metrics import apply_action_button_metrics
from yolov8.gui.widgets.gui_defaults import (
    get_gui_default,
    get_gui_float_default,
    get_gui_int_default,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _SyncSettings:
    anonymizer_target_classes: tuple[int, ...]
    anonymizer_confidence: float


class _SyncThread(QThread):
    log_msg = Signal(str)
    progress_update = Signal(object, object)
    result_ready = Signal(dict)
    error_occurred = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        *,
        host: str,
        port: int,
        username: str,
        credential: str,
        remote_path: str,
        local_path: str,
        anonymize: bool,
        anonymizer_model_path: str,
        settings: _SyncSettings,
        config: GUIConfigManager,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.host = host
        self.port = port
        self.username = username
        self.credential = credential
        self.remote_path = remote_path
        self.local_path = local_path
        self.anonymize = anonymize
        self.anonymizer_model_path = anonymizer_model_path
        self.settings = settings
        self.config = config

    def request_stop(self) -> None:
        self.requestInterruption()

    def run(self) -> None:
        from yolov8.data.remote_sync import (
            RemoteSyncCancelled,
            RemoteSyncEngine,
        )

        try:
            engine = RemoteSyncEngine(
                self.host,
                self.port,
                self.username,
                self.credential,
                cfg=self.config,
            )
            result = engine.pull_dataset(
                self.remote_path,
                self.local_path,
                progress_callback=self.progress_update.emit,
                should_cancel=self.isInterruptionRequested,
            )
            if self.isInterruptionRequested():
                raise RemoteSyncCancelled()
            self.log_msg.emit(f"同步链路已关闭: {result.get('msg', '完成')}")

            if self.anonymize:
                self.log_msg.emit("正在执行本地隐私脱敏复审...")
                from yolov8.data.anonymizer import DataAnonymizer
                from yolov8.utils.model_manager import model_manager

                model = model_manager.get_model(self.anonymizer_model_path)
                if self.isInterruptionRequested():
                    raise RemoteSyncCancelled()
                anonymizer = DataAnonymizer(
                    target_classes=list(self.settings.anonymizer_target_classes)
                )
                anonymizer.batch_process(
                    self.local_path,
                    model,
                    conf=self.settings.anonymizer_confidence,
                    should_cancel=self.isInterruptionRequested,
                )
                if self.isInterruptionRequested():
                    raise RemoteSyncCancelled()
                self.log_msg.emit("脱敏复审已完成。")

            self.result_ready.emit(result)
        except RemoteSyncCancelled:
            self.cancelled.emit()
        except Exception as exc:
            if self.isInterruptionRequested():
                self.cancelled.emit()
            else:
                logger.exception("远程数据同步失败")
                self.error_occurred.emit(str(exc))


class RemoteSyncDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.t_sync: _SyncThread | None = None
        self._config = GUIConfigManager()
        self._interactive_controls = []
        self.setWindowTitle("🌐 远端集群 SSH 数据同步")
        self.resize(620, 560)
        self._build_ui()

    @staticmethod
    def _settings() -> _SyncSettings:
        raw_classes = get_gui_default(
            "remote_sync_dialog.anonymizer_target_classes"
        )
        if not isinstance(raw_classes, (list, tuple)):
            raise ValueError("脱敏目标类别配置必须是列表")
        return _SyncSettings(
            anonymizer_target_classes=tuple(int(value) for value in raw_classes),
            anonymizer_confidence=get_gui_float_default(
                "remote_sync_dialog.anonymizer_confidence"
            ),
        )

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        notice = QLabel("目标集群需要开启 SSH/SFTP 服务。")
        notice.setObjectName("MutedText")
        root.addWidget(notice)

        self.h_edit = self._add_basic(root, "目标主机:")

        port_row = QHBoxLayout()
        port_row.addWidget(QLabel("端口:"))
        self.p_edit = QSpinBox()
        self.p_edit.setRange(1, 65535)
        self.p_edit.setValue(get_gui_int_default("remote_sync_dialog.default_port"))
        port_row.addWidget(self.p_edit, 1)
        root.addLayout(port_row)
        self._interactive_controls.append(self.p_edit)

        self.u_edit = self._add_basic(root, "用户名:")

        credential_row = QHBoxLayout()
        credential_row.addWidget(QLabel("密码或私钥路径:"))
        self.c_edit = QLineEdit()
        self.c_edit.setEchoMode(QLineEdit.EchoMode.Password)
        credential_row.addWidget(self.c_edit, 1)
        self.key_button = QPushButton("选择私钥")
        self.key_button.setObjectName("BtnSecondary")
        self.key_button.clicked.connect(self._browse_key)
        apply_action_button_metrics(self.key_button)
        credential_row.addWidget(self.key_button)
        root.addLayout(credential_row)
        self._interactive_controls.extend((self.c_edit, self.key_button))

        self.rp_edit = self._add_basic(
            root,
            "远端文件路径:",
            text=str(get_gui_default("remote_sync_dialog.default_remote_path")),
        )

        local_row = QHBoxLayout()
        local_row.addWidget(QLabel("本地落盘目录:"))
        self.lp_edit = QLineEdit()
        local_row.addWidget(self.lp_edit, 1)
        self.local_button = QPushButton("浏览")
        self.local_button.setObjectName("BtnSecondary")
        self.local_button.clicked.connect(self._browse_local_directory)
        apply_action_button_metrics(self.local_button)
        local_row.addWidget(self.local_button)
        root.addLayout(local_row)
        self._interactive_controls.extend((self.lp_edit, self.local_button))

        self.anon_chk = QCheckBox("同步后执行隐私脱敏复审")
        root.addWidget(self.anon_chk)
        self._interactive_controls.append(self.anon_chk)

        self.anon_model = self._add_basic(root, "脱敏审计模型:")
        self.anon_model.setPlaceholderText("启用脱敏复审时必填")

        self.prog = QProgressBar()
        self.prog.setRange(0, 1000)
        self.prog.setValue(0)
        self.prog.setFormat("等待开始")
        self.prog.hide()
        self.prog.setObjectName("ProgressGreen")
        root.addWidget(self.prog)

        self.log_txt = QTextEdit()
        self.log_txt.setReadOnly(True)
        self.log_txt.setObjectName("CodeDisplay")
        root.addWidget(self.log_txt, 1)

        button_row = QHBoxLayout()
        button_row.addStretch()
        self.close_button = QPushButton("关闭")
        self.close_button.setObjectName("BtnSecondary")
        self.close_button.clicked.connect(self.reject)
        apply_action_button_metrics(self.close_button)
        button_row.addWidget(self.close_button)

        self.cancel_button = QPushButton("取消同步")
        self.cancel_button.setObjectName("BtnWarning")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self._cancel)
        apply_action_button_metrics(self.cancel_button)
        button_row.addWidget(self.cancel_button)

        self.btn_run = QPushButton("开始远程同步")
        self.btn_run.setObjectName("BtnPrimary")
        self.btn_run.clicked.connect(self._run)
        apply_action_button_metrics(self.btn_run)
        button_row.addWidget(self.btn_run)
        root.addLayout(button_row)

    def _add_basic(
        self,
        layout: QVBoxLayout,
        label: str,
        text: str = "",
    ) -> QLineEdit:
        row = QHBoxLayout()
        row.addWidget(QLabel(label))
        edit = QLineEdit(text)
        row.addWidget(edit, 1)
        layout.addLayout(row)
        self._interactive_controls.append(edit)
        return edit

    def _browse_key(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择 SSH 私钥")
        if path:
            self.c_edit.setText(path)

    def _browse_local_directory(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "选择落盘目录")
        if path:
            self.lp_edit.setText(path)

    def _run(self) -> None:
        if thread_is_running(self.t_sync):
            return
        host = self.h_edit.text().strip()
        remote_path = self.rp_edit.text().strip()
        local_path = self.lp_edit.text().strip()
        if not host or not remote_path or not local_path:
            QMessageBox.warning(self, "缺失信息", "主机、远程路径和本地目录不能为空。")
            return
        anonymizer_model_path = self.anon_model.text().strip()
        if self.anon_chk.isChecked() and not Path(anonymizer_model_path).is_file():
            QMessageBox.warning(self, "缺少脱敏模型", "启用脱敏复审时需要选择有效模型。")
            return

        self.log_txt.clear()
        self.prog.show()
        self.prog.setValue(0)
        self.prog.setFormat("正在建立连接...")
        self._append_log(f"正在连接 {host}...")
        self.t_sync = _SyncThread(
            host=host,
            port=self.p_edit.value(),
            username=self.u_edit.text().strip(),
            credential=self.c_edit.text(),
            remote_path=remote_path,
            local_path=local_path,
            anonymize=self.anon_chk.isChecked(),
            anonymizer_model_path=anonymizer_model_path,
            settings=self._settings(),
            config=self._config,
            parent=self,
        )
        self.t_sync.log_msg.connect(self._append_log)
        self.t_sync.progress_update.connect(self._on_progress)
        self.t_sync.result_ready.connect(self._on_result)
        self.t_sync.error_occurred.connect(self._on_error)
        self.t_sync.cancelled.connect(self._on_cancelled)
        self.t_sync.finished.connect(self._on_thread_finished)
        self._set_running_state(True)
        self.t_sync.start()

    def _on_progress(self, transferred: object, total: object) -> None:
        try:
            transferred_bytes = max(0, int(transferred))
            total_bytes = max(0, int(total))
        except (TypeError, ValueError, OverflowError):
            return
        if total_bytes <= 0:
            return
        ratio = min(1.0, transferred_bytes / total_bytes)
        self.prog.setValue(round(ratio * 1000))
        self.prog.setFormat(
            f"{ratio:.1%} ({transferred_bytes / 1_048_576:.1f} / "
            f"{total_bytes / 1_048_576:.1f} MiB)"
        )

    def _cancel(self) -> None:
        if not thread_is_running(self.t_sync):
            return
        request_thread_stop(self.t_sync)
        self.cancel_button.setEnabled(False)
        self.prog.setFormat("正在取消...")

    def _on_result(self, _result: dict) -> None:
        self.prog.setValue(1000)
        self.prog.setFormat("同步完成")

    def _on_error(self, message: str) -> None:
        self._append_log(f"远程同步失败: {message}")
        self.prog.setFormat("同步失败")

    def _on_cancelled(self) -> None:
        self._append_log("远程同步已取消，未完成的临时文件已清理。")
        self.prog.setFormat("已取消")

    def _on_thread_finished(self) -> None:
        thread = self.t_sync
        self.t_sync = None
        self._set_running_state(False)
        delete_thread_later(thread)

    def _set_running_state(self, running: bool) -> None:
        self.btn_run.setEnabled(not running)
        self.btn_run.setText("同步中..." if running else "开始远程同步")
        self.cancel_button.setEnabled(running)
        self.close_button.setEnabled(True)
        for control in self._interactive_controls:
            control.setEnabled(not running)

    def _append_log(self, text: str) -> None:
        append_plain_text(self.log_txt, str(text))

    def shutdown_background_tasks(self, timeout_ms: int | None = None) -> bool:
        thread = self.t_sync
        if thread is None:
            return True
        if timeout_ms is None:
            timeout_ms = get_gui_int_default(
                "remote_sync_dialog.background_thread_shutdown_timeout_ms"
            )
        if not shutdown_thread(thread, timeout_ms):
            return False
        if self.t_sync is thread:
            self.t_sync = None
        delete_thread_later(thread)
        self._set_running_state(False)
        return True

    def reject(self) -> None:
        if not self.shutdown_background_tasks():
            self._append_log("远程同步仍在停止，请稍后再次关闭。")
            return
        super().reject()

    def closeEvent(self, event: QCloseEvent) -> None:
        if not self.shutdown_background_tasks():
            self._append_log("远程同步仍在停止，请稍后再次关闭。")
            event.ignore()
            return
        super().closeEvent(event)


__all__ = ["RemoteSyncDialog"]
