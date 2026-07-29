"""PySide dialog for annotation ingestion and dataset archive recovery."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QStyle,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from yolov8.data.dataset_archive_config import DatasetArchiveSettings
from yolov8.data.dataset_ingest_config import DatasetIngestSettings
from yolov8.gui.widgets.operation_status import (
    STATUS_ERROR,
    STATUS_RUNNING,
    STATUS_SUCCESS,
    STATUS_WARNING,
    set_status_label,
)
from yolov8.gui.widgets.ui_components import (
    danger_button,
    primary_button,
    section_title,
)


class _IngestThread(QThread):
    log_msg = Signal(str)
    result_ready = Signal(dict)
    error_occurred = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        mode: str,
        src_path: str,
        dst_path: str,
        overwrite: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.mode = mode
        self.src = src_path
        self.dst = dst_path
        self.overwrite = overwrite

    def run(self) -> None:
        try:
            from yolov8.data.format_ingester import FormatIngester, IngestCancelled

            ingester = FormatIngester()
            self.log_msg.emit("正在解析源标注并生成 YOLO 标签...")
            if self.mode == "voc":
                result = ingester.convert_voc_to_yolo(
                    self.src,
                    self.dst,
                    overwrite=self.overwrite,
                    should_cancel=self.isInterruptionRequested,
                )
            elif self.mode == "coco":
                result = ingester.convert_coco_to_yolo(
                    self.src,
                    self.dst,
                    overwrite=self.overwrite,
                    should_cancel=self.isInterruptionRequested,
                )
            else:
                raise ValueError(f"Unsupported ingest mode: {self.mode}")
            if result.get("error"):
                self.error_occurred.emit(str(result["error"]))
            else:
                self.result_ready.emit(result)
        except IngestCancelled:
            self.cancelled.emit()
        except Exception as exc:
            self.error_occurred.emit(str(exc))


class _VersionThread(QThread):
    log_msg = Signal(str)
    result_ready = Signal(dict)
    error_occurred = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        operation: str,
        target_dir: str,
        repository_dir: str,
        version_id: str | None = None,
        message: str = "",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.operation = operation
        self.data_dir = target_dir
        self.repository_dir = repository_dir
        self.version_id = version_id
        self.message = message

    def run(self) -> None:
        try:
            from yolov8.data.version_manager import DatasetVersionManager

            manager = DatasetVersionManager(self.data_dir, self.repository_dir)
            if self.operation == "snapshot":
                self.log_msg.emit("正在扫描数据集并写入完整性清单...")
                result = manager.create_snapshot(
                    self.message,
                    should_cancel=self.isInterruptionRequested,
                )
            elif self.operation == "rollback":
                if not self.version_id:
                    raise ValueError("Rollback version ID is required")
                self.log_msg.emit("正在校验快照并准备事务回滚...")
                result = manager.rollback_to(
                    self.version_id,
                    should_cancel=self.isInterruptionRequested,
                )
            else:
                raise ValueError(f"Unsupported version operation: {self.operation}")
            if result.get("cancelled"):
                self.cancelled.emit()
            elif result.get("error"):
                self.error_occurred.emit(str(result["error"]))
            else:
                result["operation"] = self.operation
                self.result_ready.emit(result)
        except Exception as exc:
            self.error_occurred.emit(str(exc))


class DataIngestVersionDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.ingest_settings = DatasetIngestSettings.from_config()
        self.archive_settings = DatasetArchiveSettings.from_config()
        self._ingest_thread: _IngestThread | None = None
        self._version_thread: _VersionThread | None = None
        self.t_ing: _IngestThread | None = None
        self.t_v1: _VersionThread | None = None
        self.t_v2: _VersionThread | None = None
        self.setWindowTitle("数据导入与版本恢复")
        self.resize(self.ingest_settings.ui_width, self.ingest_settings.ui_height)
        self.setMinimumSize(
            self.ingest_settings.ui_min_width,
            self.ingest_settings.ui_min_height,
        )
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(12)
        root.addWidget(section_title("数据导入与版本恢复", self))

        self.tabs = QTabWidget(self)
        self.tabs.addTab(self._build_ingest(), "标注导入")
        self.tabs.addTab(self._build_version(), "快照与回滚")
        root.addWidget(self.tabs, 1)

    def _build_ingest(self) -> QWidget:
        widget = QWidget(self)
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(12, 14, 12, 10)
        layout.setSpacing(10)

        form = QFrame(widget)
        form.setObjectName("FormSurface")
        grid = QGridLayout(form)
        grid.setContentsMargins(0, 6, 0, 6)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        grid.setColumnStretch(1, 1)

        grid.addWidget(QLabel("源格式", form), 0, 0)
        self.fmt_cmb = QComboBox(form)
        self.fmt_cmb.addItem("Pascal VOC XML 目录", "voc")
        self.fmt_cmb.addItem("COCO JSON 文件", "coco")
        self.fmt_cmb.currentIndexChanged.connect(self._update_ingest_source_hint)
        grid.addWidget(self.fmt_cmb, 0, 1, 1, 2)

        self.ing_src = self._add_path_row(
            grid,
            1,
            "标注来源",
            "选择包含 XML 文件的目录",
            self._browse_ingest_source,
        )
        self.ing_dst = self._add_path_row(
            grid,
            2,
            "输出目录",
            "选择 YOLO 标签输出目录",
            lambda: self._browse_directory(self.ing_dst, "选择标签输出目录"),
        )
        layout.addWidget(form)

        self.overwrite_check = QCheckBox("允许替换已存在的转换产物", widget)
        self.overwrite_check.setChecked(self.ingest_settings.overwrite)
        layout.addWidget(self.overwrite_check)

        action_row = QHBoxLayout()
        action_row.setSpacing(8)
        self.btn_ingest = primary_button("开始转换", parent=widget)
        self.btn_ingest.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay)
        )
        self.btn_ingest.clicked.connect(self._run_ingest)
        action_row.addWidget(self.btn_ingest)
        self.btn_ingest_cancel = QPushButton(widget)
        self.btn_ingest_cancel.setObjectName("BtnSecondary")
        self.btn_ingest_cancel.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_DialogCancelButton)
        )
        self.btn_ingest_cancel.setToolTip("取消转换")
        self.btn_ingest_cancel.setAccessibleName("取消转换")
        self.btn_ingest_cancel.setEnabled(False)
        self.btn_ingest_cancel.clicked.connect(self._cancel_ingest)
        action_row.addWidget(self.btn_ingest_cancel)
        action_row.addStretch()
        self.ingest_status = QLabel("等待操作", widget)
        self.ingest_status.setObjectName("MutedText")
        action_row.addWidget(self.ingest_status)
        layout.addLayout(action_row)

        self.ingest_progress = QProgressBar(widget)
        self.ingest_progress.setRange(0, 0)
        self.ingest_progress.setTextVisible(False)
        self.ingest_progress.hide()
        layout.addWidget(self.ingest_progress)

        self.ing_log = QTextEdit(widget)
        self.ing_log.setReadOnly(True)
        self.ing_log.setObjectName("IngestLogDisplay")
        self.ing_log.setPlaceholderText("转换结果和失败明细将在此显示")
        layout.addWidget(self.ing_log, 1)
        return widget

    def _build_version(self) -> QWidget:
        widget = QWidget(self)
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(12, 14, 12, 10)
        layout.setSpacing(10)

        form = QFrame(widget)
        form.setObjectName("FormSurface")
        grid = QGridLayout(form)
        grid.setContentsMargins(0, 6, 0, 6)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        grid.setColumnStretch(1, 1)
        self.target_repo = self._add_path_row(
            grid,
            0,
            "数据集目录",
            "选择需要快照或恢复的数据集根目录",
            lambda: self._browse_directory(self.target_repo, "选择数据集目录"),
        )
        self.snapshot_repo = self._add_path_row(
            grid,
            1,
            "快照仓库",
            "选择快照文件存放目录",
            lambda: self._browse_directory(self.snapshot_repo, "选择快照仓库"),
        )
        self.snapshot_repo.setText(str(self.archive_settings.repo_dir))
        grid.addWidget(QLabel("快照备注", form), 2, 0)
        self.snap_msg = QLineEdit(form)
        self.snap_msg.setPlaceholderText("可选")
        self.snap_msg.setClearButtonEnabled(True)
        grid.addWidget(self.snap_msg, 2, 1, 1, 2)
        layout.addWidget(form)

        action_row = QHBoxLayout()
        action_row.setSpacing(8)
        self.btn_snap = primary_button("创建快照", parent=widget)
        self.btn_snap.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_DialogSaveButton)
        )
        self.btn_snap.clicked.connect(self._run_snapshot)
        action_row.addWidget(self.btn_snap)
        self.btn_roll = danger_button("从快照回滚", parent=widget)
        self.btn_roll.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_ArrowBack)
        )
        self.btn_roll.clicked.connect(self._run_rollback)
        action_row.addWidget(self.btn_roll)
        self.btn_version_cancel = QPushButton(widget)
        self.btn_version_cancel.setObjectName("BtnSecondary")
        self.btn_version_cancel.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_DialogCancelButton)
        )
        self.btn_version_cancel.setToolTip("取消快照操作")
        self.btn_version_cancel.setAccessibleName("取消快照操作")
        self.btn_version_cancel.setEnabled(False)
        self.btn_version_cancel.clicked.connect(self._cancel_version)
        action_row.addWidget(self.btn_version_cancel)
        action_row.addStretch()
        self.version_status = QLabel("等待操作", widget)
        self.version_status.setObjectName("MutedText")
        action_row.addWidget(self.version_status)
        layout.addLayout(action_row)

        self.version_progress = QProgressBar(widget)
        self.version_progress.setRange(0, 0)
        self.version_progress.setTextVisible(False)
        self.version_progress.hide()
        layout.addWidget(self.version_progress)

        self.ver_log = QTextEdit(widget)
        self.ver_log.setReadOnly(True)
        self.ver_log.setObjectName("VersionLogDisplay")
        self.ver_log.setPlaceholderText("快照、校验和回滚结果将在此显示")
        layout.addWidget(self.ver_log, 1)
        return widget

    def _add_path_row(
        self,
        layout: QGridLayout,
        row: int,
        label: str,
        placeholder: str,
        browse_callback,
    ) -> QLineEdit:
        layout.addWidget(QLabel(label, self), row, 0)
        edit = QLineEdit(self)
        edit.setPlaceholderText(placeholder)
        edit.setClearButtonEnabled(True)
        layout.addWidget(edit, row, 1)
        button = QPushButton(self)
        button.setObjectName("BtnSecondary")
        button.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_DirOpenIcon)
        )
        button.setToolTip(f"选择{label}")
        button.setAccessibleName(f"选择{label}")
        button.clicked.connect(browse_callback)
        layout.addWidget(button, row, 2)
        return edit

    def _update_ingest_source_hint(self) -> None:
        if self.fmt_cmb.currentData() == "coco":
            self.ing_src.setPlaceholderText("选择 COCO 标注 JSON 文件")
        else:
            self.ing_src.setPlaceholderText("选择包含 XML 文件的目录")

    def _browse_ingest_source(self) -> None:
        if self.fmt_cmb.currentData() == "coco":
            selected, _ = QFileDialog.getOpenFileName(
                self,
                "选择 COCO 标注文件",
                "",
                "JSON (*.json)",
            )
        else:
            selected = QFileDialog.getExistingDirectory(self, "选择 VOC XML 目录")
        if selected:
            self.ing_src.setText(selected)

    def _browse_directory(self, edit: QLineEdit, title: str) -> None:
        selected = QFileDialog.getExistingDirectory(self, title, edit.text().strip())
        if selected:
            edit.setText(selected)

    def _validated_ingest_paths(self) -> tuple[str, str] | None:
        source_text = self.ing_src.text().strip()
        output_text = self.ing_dst.text().strip()
        if not source_text or not output_text:
            QMessageBox.warning(self, "路径不完整", "请选择标注来源和输出目录。")
            return None
        source = Path(source_text).expanduser()
        mode = str(self.fmt_cmb.currentData())
        source_valid = source.is_dir() if mode == "voc" else source.is_file()
        if not source_valid:
            expected = "目录" if mode == "voc" else "文件"
            QMessageBox.warning(self, "标注来源无效", f"所选标注来源不是有效{expected}。")
            return None
        output = Path(output_text).expanduser()
        if output.exists() and not output.is_dir():
            QMessageBox.warning(self, "输出路径无效", "输出路径存在但不是目录。")
            return None
        return str(source.resolve()), str(output.resolve())

    def _validated_version_paths(self) -> tuple[str, str] | None:
        dataset_text = self.target_repo.text().strip()
        repository_text = self.snapshot_repo.text().strip()
        if not dataset_text or not repository_text:
            QMessageBox.warning(self, "路径不完整", "请选择数据集目录和快照仓库。")
            return None
        dataset = Path(dataset_text).expanduser()
        repository = Path(repository_text).expanduser()
        if not dataset.is_dir():
            QMessageBox.warning(self, "数据集无效", "数据集目录不存在或不是目录。")
            return None
        if repository.exists() and not repository.is_dir():
            QMessageBox.warning(self, "快照仓库无效", "快照仓库路径存在但不是目录。")
            return None
        return str(dataset.resolve()), str(repository.resolve())

    def _run_ingest(self) -> None:
        if self._ingest_thread is not None and self._ingest_thread.isRunning():
            return
        paths = self._validated_ingest_paths()
        if paths is None:
            return
        source, output = paths
        self.ing_log.clear()
        self._set_ingest_running(True)
        set_status_label(self.ingest_status, "正在转换", STATUS_RUNNING)
        thread = _IngestThread(
            str(self.fmt_cmb.currentData()),
            source,
            output,
            self.overwrite_check.isChecked(),
            self,
        )
        self._ingest_thread = self.t_ing = thread
        thread.log_msg.connect(self.ing_log.append)
        thread.result_ready.connect(self._on_ingest_result)
        thread.error_occurred.connect(self._on_ingest_error)
        thread.cancelled.connect(self._on_ingest_cancelled)
        thread.finished.connect(self._on_ingest_finished)
        thread.start()

    def _run_snapshot(self) -> None:
        paths = self._validated_version_paths()
        if paths is None or self._version_is_running():
            return
        dataset, repository = paths
        self.ver_log.clear()
        self._set_version_running(True)
        set_status_label(self.version_status, "正在创建快照", STATUS_RUNNING)
        thread = _VersionThread(
            "snapshot",
            dataset,
            repository,
            message=self.snap_msg.text().strip(),
            parent=self,
        )
        self._version_thread = self.t_v1 = thread
        self._connect_version_thread(thread)
        thread.start()

    def _run_rollback(self) -> None:
        paths = self._validated_version_paths()
        if paths is None or self._version_is_running():
            return
        dataset, repository = paths
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "选择数据集快照",
            repository,
            "ZIP (*.zip)",
        )
        if not selected:
            return
        archive = Path(selected).resolve()
        repository = str(archive.parent)
        self.snapshot_repo.setText(repository)
        choice = QMessageBox.warning(
            self,
            "确认回滚数据集",
            "当前数据集将替换为所选快照。回滚前会保留当前数据备份，是否继续？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if choice != QMessageBox.StandardButton.Yes:
            return
        self.ver_log.clear()
        self._set_version_running(True)
        set_status_label(self.version_status, "正在回滚", STATUS_RUNNING)
        thread = _VersionThread(
            "rollback",
            dataset,
            repository,
            version_id=archive.stem,
            parent=self,
        )
        self._version_thread = self.t_v2 = thread
        self._connect_version_thread(thread)
        thread.start()

    def _connect_version_thread(self, thread: _VersionThread) -> None:
        thread.log_msg.connect(self.ver_log.append)
        thread.result_ready.connect(self._on_version_result)
        thread.error_occurred.connect(self._on_version_error)
        thread.cancelled.connect(self._on_version_cancelled)
        thread.finished.connect(self._on_version_finished)

    def _version_is_running(self) -> bool:
        return self._version_thread is not None and self._version_thread.isRunning()

    def _set_ingest_running(self, running: bool) -> None:
        self.btn_ingest.setEnabled(not running)
        self.btn_ingest_cancel.setEnabled(running)
        self.ingest_progress.setVisible(running)

    def _set_version_running(self, running: bool) -> None:
        self.btn_snap.setEnabled(not running)
        self.btn_roll.setEnabled(not running)
        self.btn_version_cancel.setEnabled(running)
        self.version_progress.setVisible(running)

    def _cancel_ingest(self) -> None:
        thread = self._ingest_thread
        if thread is not None and thread.isRunning():
            thread.requestInterruption()
            self.btn_ingest_cancel.setEnabled(False)
            set_status_label(self.ingest_status, "正在取消", STATUS_WARNING)

    def _cancel_version(self) -> None:
        thread = self._version_thread
        if thread is not None and thread.isRunning():
            thread.requestInterruption()
            self.btn_version_cancel.setEnabled(False)
            set_status_label(self.version_status, "正在取消", STATUS_WARNING)

    def _on_ingest_result(self, result: dict) -> None:
        partial = result.get("status") == "partial"
        set_status_label(
            self.ingest_status,
            "部分完成" if partial else "转换完成",
            STATUS_WARNING if partial else STATUS_SUCCESS,
        )
        self.ing_log.append(
            "已转换 {converted} 个样本，写入 {written} 条标注，跳过 {skipped} 条。".format(
                converted=result.get("converted_images", result.get("success", 0)),
                written=result.get("annotations_written", 0),
                skipped=result.get("annotations_skipped", 0),
            )
        )
        self.ing_log.append(f"类别文件: {result.get('classes_file', '--')}")
        self.ing_log.append(f"转换报告: {result.get('report_file', '--')}")
        for failure in result.get("failures", []):
            self.ing_log.append(
                f"失败: {failure.get('source', '--')} - {failure.get('reason', '--')}"
            )

    def _on_ingest_error(self, message: str) -> None:
        set_status_label(self.ingest_status, "转换失败", STATUS_ERROR)
        self.ing_log.append(f"转换失败: {message}")

    def _on_ingest_cancelled(self) -> None:
        set_status_label(self.ingest_status, "已取消", STATUS_WARNING)
        self.ing_log.append("转换已由用户取消。")

    def _on_ingest_finished(self) -> None:
        self._set_ingest_running(False)

    def _on_version_result(self, result: dict) -> None:
        if result.get("operation") == "snapshot":
            set_status_label(self.version_status, "快照已创建", STATUS_SUCCESS)
            self.ver_log.append(f"版本: {result.get('version_id', '--')}")
            self.ver_log.append(f"文件数: {result.get('file_count', 0)}")
            self.ver_log.append(f"压缩大小: {result.get('zip_size_mb', 0.0):.2f} MB")
            self.ver_log.append(f"归档哈希: {result.get('archive_sha256', '--')}")
            return
        verified = bool(result.get("integrity_verified"))
        set_status_label(
            self.version_status,
            "回滚完成" if verified else "回滚完成，未验证清单",
            STATUS_SUCCESS if verified else STATUS_WARNING,
        )
        self.ver_log.append(f"恢复文件数: {result.get('restored_files', 0)}")
        self.ver_log.append(f"完整性校验: {'通过' if verified else '缺少清单'}")
        if result.get("backup_path"):
            self.ver_log.append(f"回滚前备份: {result['backup_path']}")

    def _on_version_error(self, message: str) -> None:
        set_status_label(self.version_status, "操作失败", STATUS_ERROR)
        self.ver_log.append(f"操作失败: {message}")

    def _on_version_cancelled(self) -> None:
        set_status_label(self.version_status, "已取消", STATUS_WARNING)
        self.ver_log.append("快照操作已由用户取消。")

    def _on_version_finished(self) -> None:
        self._set_version_running(False)

    def closeEvent(self, event: QCloseEvent) -> None:
        threads = {
            thread
            for thread in (self._ingest_thread, self._version_thread)
            if thread is not None and thread.isRunning()
        }
        for thread in threads:
            thread.requestInterruption()
        wait_ms = max(
            self.ingest_settings.ui_close_wait_ms,
            self.archive_settings.ui_close_wait_ms,
        )
        for thread in threads:
            if not thread.wait(wait_ms):
                QMessageBox.information(
                    self,
                    "正在安全停止",
                    "后台操作仍在清理临时文件，请稍后再次关闭。",
                )
                event.ignore()
                return
        event.accept()


__all__ = ["DataIngestVersionDialog"]
