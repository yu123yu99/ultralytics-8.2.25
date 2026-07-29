"""PySide semantic dataset version history dialog."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QStyle,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from yolov8.data.dataset_archive_config import DatasetArchiveSettings
from yolov8.data.dataset_versioning import (
    DatasetVersionCancelled,
    DatasetVersionManager,
)
from yolov8.gui.widgets.operation_status import (
    STATUS_ERROR,
    STATUS_RUNNING,
    STATUS_SUCCESS,
    STATUS_WARNING,
    set_status_label,
)
from yolov8.gui.widgets.ui_components import (
    danger_button,
    muted_label,
    primary_button,
    secondary_button,
    section_title,
)


class _SemanticVersionThread(QThread):
    result_ready = Signal(dict)
    error_occurred = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        manager: DatasetVersionManager,
        operation: str,
        payload: dict[str, Any],
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.manager = manager
        self.operation = operation
        self.payload = payload

    def run(self) -> None:
        try:
            if self.operation == "create":
                version = self.manager.create_version(
                    **self.payload,
                    should_cancel=self.isInterruptionRequested,
                )
                self.result_ready.emit(
                    {
                        "operation": "create",
                        "version_id": version.version_id,
                        "snapshot_path": version.snapshot_path,
                    }
                )
                return
            if self.operation == "rollback":
                success = self.manager.rollback_to_version(
                    **self.payload,
                    should_cancel=self.isInterruptionRequested,
                )
                if not success:
                    message = self.manager.last_rollback_result.get(
                        "error",
                        "Dataset rollback failed",
                    )
                    self.error_occurred.emit(str(message))
                    return
                self.result_ready.emit(
                    {
                        "operation": "rollback",
                        **self.manager.last_rollback_result,
                    }
                )
                return
            raise ValueError(f"Unsupported semantic version operation: {self.operation}")
        except DatasetVersionCancelled:
            self.cancelled.emit()
        except Exception as exc:
            self.error_occurred.emit(str(exc))


class VersionControlDialog(QDialog):
    def __init__(self, images_dir: str, labels_dir: str, parent=None) -> None:
        super().__init__(parent)
        self.settings = DatasetArchiveSettings.from_config()
        self.images_dir = str(Path(images_dir).expanduser().resolve())
        self.labels_dir = str(Path(labels_dir).expanduser().resolve())
        self.datasets_dir = str(Path(self.images_dir).parent)
        self.versions_dir = str(
            Path(self.datasets_dir) / self.settings.semantic_repository_subdir
        )
        self.manager = DatasetVersionManager(
            datasets_dir=self.datasets_dir,
            versions_dir=self.versions_dir,
        )
        self._thread: _SemanticVersionThread | None = None
        self.setWindowTitle("数据集版本管理")
        self.resize(self.settings.ui_width, self.settings.ui_height)
        self.setMinimumSize(self.settings.ui_min_width, self.settings.ui_min_height)
        self._build_ui()
        self.load_versions()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(10)
        root.addWidget(section_title("数据集版本管理", self))
        self.path_label = muted_label(
            f"当前数据集: {self.datasets_dir}",
            word_wrap=True,
            parent=self,
        )
        root.addWidget(self.path_label)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        left = QWidget(splitter)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 8, 0)
        left_layout.setSpacing(8)
        left_layout.addWidget(QLabel("历史版本", left))
        self.list_versions = QListWidget(left)
        self.list_versions.setObjectName("DatasetVersionList")
        self.list_versions.currentRowChanged.connect(self.on_version_selected)
        left_layout.addWidget(self.list_versions, 1)
        self.btn_create = primary_button("创建快照", parent=left)
        self.btn_create.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_DialogSaveButton)
        )
        self.btn_create.clicked.connect(self.on_create_snapshot)
        left_layout.addWidget(self.btn_create)

        right = QWidget(splitter)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(8, 0, 0, 0)
        right_layout.setSpacing(8)
        right_layout.addWidget(QLabel("版本详情", right))
        self.text_detail = QTextEdit(right)
        self.text_detail.setObjectName("DatasetVersionDetail")
        self.text_detail.setReadOnly(True)
        right_layout.addWidget(self.text_detail, 1)

        actions = QHBoxLayout()
        actions.setSpacing(8)
        self.btn_compare = secondary_button("比较上一版本", parent=right)
        self.btn_compare.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_FileDialogDetailedView)
        )
        self.btn_compare.clicked.connect(self.on_compare)
        actions.addWidget(self.btn_compare)
        self.btn_rollback = danger_button("回滚到此版本", parent=right)
        self.btn_rollback.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_ArrowBack)
        )
        self.btn_rollback.clicked.connect(self.on_rollback)
        actions.addWidget(self.btn_rollback)
        self.btn_cancel = QPushButton(right)
        self.btn_cancel.setObjectName("BtnSecondary")
        self.btn_cancel.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_DialogCancelButton)
        )
        self.btn_cancel.setToolTip("取消当前版本操作")
        self.btn_cancel.setAccessibleName("取消当前版本操作")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._cancel_worker)
        actions.addWidget(self.btn_cancel)
        actions.addStretch()
        right_layout.addLayout(actions)
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)
        root.addWidget(splitter, 1)

        status_row = QHBoxLayout()
        self.progress = QProgressBar(self)
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.hide()
        status_row.addWidget(self.progress, 1)
        self.status_label = QLabel("等待操作", self)
        self.status_label.setObjectName("MutedText")
        status_row.addWidget(self.status_label)
        root.addLayout(status_row)

    def load_versions(self) -> None:
        selected_id = self._selected_version_id()
        self.list_versions.clear()
        selected_row = -1
        try:
            versions = self.manager.list_versions()
        except Exception as exc:
            set_status_label(self.status_label, "版本加载失败", STATUS_ERROR)
            self.text_detail.setText(str(exc))
            self._update_action_state()
            return
        for row, version in enumerate(versions):
            item = QListWidgetItem(f"[{version.created_at[:10]}] {version.name}")
            item.setData(Qt.ItemDataRole.UserRole, version.version_id)
            item.setToolTip(version.description or version.version_id)
            self.list_versions.addItem(item)
            if version.version_id == selected_id:
                selected_row = row
        if self.list_versions.count():
            self.list_versions.setCurrentRow(max(0, selected_row))
        else:
            self.text_detail.setText("暂无历史版本")
        self._update_action_state()

    def _selected_version_id(self) -> str:
        item = self.list_versions.currentItem() if hasattr(self, "list_versions") else None
        return str(item.data(Qt.ItemDataRole.UserRole)) if item is not None else ""

    def _update_action_state(self) -> None:
        has_selection = bool(self._selected_version_id())
        running = self._thread is not None and self._thread.isRunning()
        self.btn_create.setEnabled(not running)
        self.btn_compare.setEnabled(has_selection and not running)
        self.btn_rollback.setEnabled(has_selection and not running)
        self.btn_cancel.setEnabled(running)
        self.progress.setVisible(running)

    def on_version_selected(self, row: int) -> None:
        if row < 0:
            self.text_detail.setText("暂无历史版本")
            self._update_action_state()
            return
        version = self.manager.versions.get(self._selected_version_id())
        if version is None:
            self._update_action_state()
            return
        classes = ", ".join(version.classes) if version.classes else "无"
        integrity = "可校验" if version.snapshot_path else "仅元数据"
        self.text_detail.setText(
            f"版本 ID: {version.version_id}\n"
            f"名称: {version.name}\n"
            f"时间: {version.created_at}\n"
            f"描述: {version.description or '无'}\n\n"
            f"图像: {version.images_count}\n"
            f"标签: {version.labels_count}\n"
            f"类别: {classes}\n"
            f"快照: {integrity}\n"
            f"数据哈希: {version.dataset_hash}"
        )
        self._update_action_state()

    def on_create_snapshot(self) -> None:
        if self._thread is not None and self._thread.isRunning():
            return
        name, accepted = QInputDialog.getText(self, "创建快照", "快照名称")
        if not accepted or not name.strip():
            return
        description, description_accepted = QInputDialog.getText(
            self,
            "创建快照",
            "描述（可选）",
        )
        classes_path = Path(self.datasets_dir) / self.settings.semantic_classes_filename
        payload = {
            "name": name.strip(),
            "description": description if description_accepted else "",
            "images_dir": self.images_dir,
            "labels_dir": self.labels_dir,
            "classes_file": str(classes_path) if classes_path.is_file() else None,
            "create_snapshot": True,
        }
        self._start_worker("create", payload, "正在创建快照")

    def on_compare(self) -> None:
        row = self.list_versions.currentRow()
        if row < 0 or row + 1 >= self.list_versions.count():
            QMessageBox.information(self, "无法比较", "所选版本没有更早的相邻版本。")
            return
        earlier_id = str(
            self.list_versions.item(row + 1).data(Qt.ItemDataRole.UserRole)
        )
        current_id = self._selected_version_id()
        comparison = self.manager.compare_versions(earlier_id, current_id)
        if comparison.get("error"):
            QMessageBox.warning(self, "比较失败", str(comparison["error"]))
            return
        differences = comparison["differences"]
        QMessageBox.information(
            self,
            "版本比较",
            "图像增减: {images}\n标签增减: {labels}\n新增类别: {added}\n"
            "移除类别: {removed}\n训练集增减: {train}\n验证集增减: {val}\n"
            "测试集增减: {test}".format(
                images=differences["images_diff"],
                labels=differences["labels_diff"],
                added=", ".join(differences["classes_added"]) or "无",
                removed=", ".join(differences["classes_removed"]) or "无",
                train=differences["train_diff"],
                val=differences["val_diff"],
                test=differences["test_diff"],
            ),
        )

    def on_rollback(self) -> None:
        version_id = self._selected_version_id()
        if not version_id or (self._thread is not None and self._thread.isRunning()):
            return
        answer = QMessageBox.warning(
            self,
            "确认回滚",
            "当前图像、标签和类别文件将替换为所选版本。回滚前会保留当前数据备份。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self._start_worker(
            "rollback",
            {
                "version_id": version_id,
                "target_images_dir": self.images_dir,
                "target_labels_dir": self.labels_dir,
                "backup_current": True,
            },
            "正在回滚数据集",
        )

    def _start_worker(
        self,
        operation: str,
        payload: dict[str, Any],
        status: str,
    ) -> None:
        set_status_label(self.status_label, status, STATUS_RUNNING)
        thread = _SemanticVersionThread(self.manager, operation, payload, self)
        self._thread = thread
        thread.result_ready.connect(self._on_worker_result)
        thread.error_occurred.connect(self._on_worker_error)
        thread.cancelled.connect(self._on_worker_cancelled)
        thread.finished.connect(self._on_worker_finished)
        self._update_action_state()
        thread.start()

    def _cancel_worker(self) -> None:
        thread = self._thread
        if thread is not None and thread.isRunning():
            thread.requestInterruption()
            self.btn_cancel.setEnabled(False)
            set_status_label(self.status_label, "正在取消", STATUS_WARNING)

    def _on_worker_result(self, result: dict[str, Any]) -> None:
        if result.get("operation") == "create":
            set_status_label(self.status_label, "快照已创建", STATUS_SUCCESS)
            self.load_versions()
            return
        set_status_label(self.status_label, "回滚完成", STATUS_SUCCESS)
        backup_path = str(result.get("backup_path") or "")
        message = "数据集已恢复。"
        if backup_path:
            message += f"\n回滚前备份: {backup_path}"
        QMessageBox.information(self, "回滚完成", message)
        self.accept()

    def _on_worker_error(self, message: str) -> None:
        set_status_label(self.status_label, "操作失败", STATUS_ERROR)
        QMessageBox.critical(self, "版本操作失败", message)

    def _on_worker_finished(self) -> None:
        self._update_action_state()

    def _on_worker_cancelled(self) -> None:
        set_status_label(self.status_label, "已取消", STATUS_WARNING)

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._thread is not None and self._thread.isRunning():
            self._thread.requestInterruption()
            if self._thread.wait(self.settings.ui_close_wait_ms):
                event.accept()
                return
            QMessageBox.information(
                self,
                "操作尚未完成",
                "后台正在安全处理数据集，请在操作结束后关闭窗口。",
            )
            event.ignore()
            return
        event.accept()


__all__ = ["VersionControlDialog"]
