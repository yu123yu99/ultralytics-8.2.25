#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Model marketplace dialog with cancellable inventory and sync workers."""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpacerItem,
    QVBoxLayout,
)

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.widgets.background_thread_lifecycle import (
    delete_thread_later,
    request_thread_stop,
    shutdown_thread,
    thread_is_running,
)
from yolov8.gui.widgets.control_metrics import apply_action_button_metrics
from yolov8.gui.widgets.gui_defaults import get_gui_int_default
from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.utils.common.path import get_path_helper

logger = logging.getLogger(__name__)


class _AssetWorkerThread(QThread):
    log_line = Signal(str)
    updates_ready = Signal(list)
    sync_ready = Signal(dict)
    error_occurred = Signal(str)
    cancelled = Signal()

    def __init__(self, models: list[str] | None, parent=None) -> None:
        super().__init__(parent)
        self._models = None if models is None else list(models)

    def request_stop(self) -> None:
        self.requestInterruption()

    def run(self) -> None:
        try:
            from yolov8.deployment.asset_hub import AssetHub

            weights_dir = str(get_path_helper().get_gui_ptfiles_dir(create=True))
            hub = AssetHub(target_path=weights_dir)
            if self.isInterruptionRequested():
                self.cancelled.emit()
                return

            if self._models is None:
                updates = hub.check_for_updates()
                if self.isInterruptionRequested():
                    self.cancelled.emit()
                    return
                self.updates_ready.emit(list(updates))
                return

            outcomes: dict[str, bool] = {}
            for model_name in self._models:
                if self.isInterruptionRequested():
                    self.cancelled.emit()
                    return
                self.log_line.emit(f"正在同步: {model_name}")
                model_outcome = hub.hot_sync([model_name])
                succeeded = bool(model_outcome.get(model_name, False))
                outcomes[model_name] = succeeded
                self.log_line.emit(
                    f"{'  已完成' if succeeded else '  失败'}: {model_name}"
                )
            if self.isInterruptionRequested():
                self.cancelled.emit()
                return
            self.sync_ready.emit(outcomes)
        except Exception as exc:
            if self.isInterruptionRequested():
                self.cancelled.emit()
            else:
                logger.exception("模型资产操作失败")
                self.error_occurred.emit(str(exc))


class ModelMarketplaceDialog(QDialog):
    """Display local model assets and synchronize missing configured assets."""

    def __init__(self, parent=None, **_kwargs) -> None:
        super().__init__(parent)
        self._config = GUIConfigManager()
        self._sync_thread: _AssetWorkerThread | None = None
        self._missing_models: list[str] = []
        self.setWindowTitle("模型市场")
        self.setMinimumSize(560, 500)
        self.setModal(True)
        self._build_ui()
        self._populate()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(10)

        title = QLabel("模型市场")
        title.setObjectName("CardTitleAccent")
        root.addWidget(title)

        self._list = QListWidget()
        self._list.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        root.addWidget(self._list, 1)

        self._selected_label = QLabel("当前模型: -")
        self._selected_label.setObjectName("MutedText")
        root.addWidget(self._selected_label)

        sync_row = QHBoxLayout()
        self._sync_status_lbl = QLabel("")
        self._sync_status_lbl.setObjectName("SecondaryText")
        sync_row.addWidget(self._sync_status_lbl, 1)

        self._btn_check = QPushButton("检查更新")
        self._btn_check.setObjectName("BtnSecondary")
        self._btn_check.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_check.clicked.connect(self._on_check_updates)
        apply_action_button_metrics(self._btn_check)
        sync_row.addWidget(self._btn_check)

        self._btn_sync = QPushButton("同步缺失模型")
        self._btn_sync.setObjectName("BtnPrimary")
        self._btn_sync.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_sync.setEnabled(False)
        self._btn_sync.clicked.connect(self._on_sync)
        apply_action_button_metrics(self._btn_sync)
        sync_row.addWidget(self._btn_sync)
        root.addLayout(sync_row)

        self._sync_progress = QProgressBar()
        self._sync_progress.setRange(0, 0)
        self._sync_progress.setVisible(False)
        self._sync_progress.setObjectName("ProgressCyan")
        root.addWidget(self._sync_progress)

        button_row = QHBoxLayout()
        button_row.addSpacerItem(
            QSpacerItem(
                0,
                0,
                QSizePolicy.Policy.Expanding,
                QSizePolicy.Policy.Minimum,
            )
        )

        self._btn_close = QPushButton("关闭")
        self._btn_close.setObjectName("BtnSecondary")
        self._btn_close.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_close.clicked.connect(self.reject)
        apply_action_button_metrics(self._btn_close)
        button_row.addWidget(self._btn_close)

        self._btn_cancel = QPushButton("取消任务")
        self._btn_cancel.setObjectName("BtnWarning")
        self._btn_cancel.setEnabled(False)
        self._btn_cancel.clicked.connect(self._on_cancel)
        apply_action_button_metrics(self._btn_cancel)
        button_row.addWidget(self._btn_cancel)

        self._btn_select = QPushButton("使用此模型")
        self._btn_select.setObjectName("BtnPrimary")
        self._btn_select.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_select.setEnabled(False)
        self._btn_select.clicked.connect(self._on_select)
        apply_action_button_metrics(self._btn_select)
        button_row.addWidget(self._btn_select)
        root.addLayout(button_row)

        self._list.itemSelectionChanged.connect(
            self._on_item_selection_changed
        )

    def _populate(self) -> None:
        self._list.clear()
        current_model_name = Path(self._config.get_model_path()).name
        weights_dir = get_path_helper().get_gui_ptfiles_dir()
        models_found = sorted(weights_dir.glob("*.pt")) if weights_dir.is_dir() else []

        if not models_found:
            placeholder = QListWidgetItem("本地模型目录中暂无 .pt 文件")
            placeholder.setFlags(Qt.ItemFlag.NoItemFlags)
            placeholder.setForeground(Qt.GlobalColor.darkGray)
            self._list.addItem(placeholder)
            return

        for model_path in models_found:
            relative_path = f"yolov8/weights/{model_path.name}"
            item = QListWidgetItem(model_path.name)
            item.setData(Qt.ItemDataRole.UserRole, relative_path)
            if model_path.name == current_model_name:
                item.setText(f"{model_path.name}  (active)")
                item.setForeground(Qt.GlobalColor.green)
            self._list.addItem(item)

    def _on_item_selection_changed(self) -> None:
        items = self._list.selectedItems()
        selectable = bool(
            items and items[0].data(Qt.ItemDataRole.UserRole)
        )
        self._btn_select.setEnabled(
            selectable and not thread_is_running(self._sync_thread)
        )
        self._selected_label.setText(
            f"已选择: {items[0].text()}" if selectable else "当前模型: -"
        )

    def _on_select(self) -> None:
        items = self._list.selectedItems()
        if not items:
            return
        relative_path = items[0].data(Qt.ItemDataRole.UserRole)
        if not relative_path:
            return
        self._config.set_model_path(relative_path)
        self._config.save()
        self.accept()

    def _on_check_updates(self) -> None:
        if thread_is_running(self._sync_thread):
            return
        self._start_worker(None, "正在检查模型清单...")

    def _on_sync(self) -> None:
        if not self._missing_models or thread_is_running(self._sync_thread):
            return
        self._start_worker(self._missing_models, "正在同步缺失模型...")

    def _start_worker(self, models: list[str] | None, status: str) -> None:
        self._sync_thread = _AssetWorkerThread(models, parent=self)
        self._sync_thread.log_line.connect(self._sync_status_lbl.setText)
        self._sync_thread.updates_ready.connect(self._on_updates_ready)
        self._sync_thread.sync_ready.connect(self._on_sync_done)
        self._sync_thread.error_occurred.connect(self._on_error)
        self._sync_thread.cancelled.connect(self._on_cancelled)
        self._sync_thread.finished.connect(self._on_thread_finished)
        self._sync_status_lbl.setText(status)
        self._set_running_state(True)
        self._sync_thread.start()

    def _on_updates_ready(self, missing: list[str]) -> None:
        self._missing_models = [str(model) for model in missing]
        if self._missing_models:
            self._sync_status_lbl.setText(
                f"发现 {len(self._missing_models)} 个缺失模型: "
                + ", ".join(self._missing_models)
            )
        else:
            self._sync_status_lbl.setText("模型资产已是最新状态")

    def _on_sync_done(self, outcomes: dict) -> None:
        succeeded = [name for name, value in outcomes.items() if value]
        failed = [name for name, value in outcomes.items() if not value]
        self._missing_models = failed
        self._sync_status_lbl.setText(
            f"同步完成: 成功 {len(succeeded)}，失败 {len(failed)}"
        )
        self._populate()
        try:
            ToastNotification.show_message(
                f"模型同步完成: 成功 {len(succeeded)}，失败 {len(failed)}",
                level="OK" if not failed else "WARN",
            )
        except Exception as exc:
            logger.warning("模型同步通知显示失败: %s", exc)

    def _on_error(self, message: str) -> None:
        self._sync_status_lbl.setText(f"任务失败: {message}")

    def _on_cancel(self) -> None:
        if not thread_is_running(self._sync_thread):
            return
        request_thread_stop(self._sync_thread)
        self._btn_cancel.setEnabled(False)
        self._sync_status_lbl.setText("正在取消，等待当前模型操作结束...")

    def _on_cancelled(self) -> None:
        self._sync_status_lbl.setText("模型资产任务已取消")

    def _on_thread_finished(self) -> None:
        thread = self._sync_thread
        self._sync_thread = None
        self._set_running_state(False)
        delete_thread_later(thread)

    def _set_running_state(self, running: bool) -> None:
        self._sync_progress.setVisible(running)
        self._btn_check.setEnabled(not running)
        self._btn_sync.setEnabled(not running and bool(self._missing_models))
        self._btn_cancel.setEnabled(running)
        self._btn_close.setEnabled(True)
        self._list.setEnabled(not running)
        if not running:
            self._on_item_selection_changed()
        else:
            self._btn_select.setEnabled(False)

    def shutdown_background_tasks(self, timeout_ms: int | None = None) -> bool:
        thread = self._sync_thread
        if thread is None:
            return True
        if timeout_ms is None:
            timeout_ms = get_gui_int_default(
                "model_marketplace_dialog.background_thread_shutdown_timeout_ms"
            )
        if not shutdown_thread(thread, timeout_ms):
            return False
        if self._sync_thread is thread:
            self._sync_thread = None
        delete_thread_later(thread)
        self._set_running_state(False)
        return True

    def reject(self) -> None:
        if not self.shutdown_background_tasks():
            self._sync_status_lbl.setText(
                "模型资产任务仍在停止，请稍后再次关闭"
            )
            return
        super().reject()

    def closeEvent(self, event: QCloseEvent) -> None:
        if not self.shutdown_background_tasks():
            self._sync_status_lbl.setText(
                "模型资产任务仍在停止，请稍后再次关闭"
            )
            event.ignore()
            return
        super().closeEvent(event)


__all__ = ["ModelMarketplaceDialog"]
