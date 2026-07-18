"""PySide6 dialog for teacher-assisted label auditing."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
)

from yolov8.data.label_cleaner_config import (
    LabelCleanerSettings,
    load_label_cleaner_settings,
)


class _CleanThread(QThread):
    log_msg = Signal(str)
    result_ready = Signal(dict)
    failed = Signal(str)

    def __init__(
        self,
        teacher_path: str,
        image_dir: str,
        label_dir: str,
        confidence: float,
        shift_iou: float,
        settings: LabelCleanerSettings,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.teacher_path = teacher_path
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.confidence = confidence
        self.shift_iou = shift_iou
        self.settings = settings

    def run(self) -> None:
        try:
            from yolov8.data.label_cleaner import LabelCleaner
            from yolov8.utils.model_manager import model_manager

            self.log_msg.emit("正在从模型池加载教师模型...")
            teacher = model_manager.get_model(
                self.teacher_path,
                device=self.settings.device,
            )
            cleaner = LabelCleaner(model=teacher, settings=self.settings)
            self.log_msg.emit("教师模型已就绪，开始审计数据集...")
            result = cleaner.audit_dataset(
                self.image_dir,
                self.label_dir,
                self.confidence,
                self.shift_iou,
                should_stop=self.isInterruptionRequested,
            )
            self.result_ready.emit(result)
        except Exception as exc:
            message = f"标签审计失败: {exc}"
            self.log_msg.emit(message)
            self.failed.emit(str(exc))


class LabelCleanerDialog(QDialog):
    def __init__(
        self,
        parent=None,
        *,
        settings: LabelCleanerSettings | None = None,
    ) -> None:
        super().__init__(parent)
        self.settings = settings or load_label_cleaner_settings()
        self.thread_cln: _CleanThread | None = None
        self.setWindowTitle("智能标签审计")
        self.resize(640, 480)
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(12)

        heading = QLabel("教师模型标签审计")
        heading.setObjectName("DialogSectionTitle")
        root.addWidget(heading)

        form = QFormLayout()
        form.setSpacing(10)
        self.t_edit = self._add_path_row(
            form,
            "教师模型",
            "选择用于复检的 .pt 模型",
            is_directory=False,
        )
        self.i_edit = self._add_path_row(
            form,
            "图像目录",
            "选择待审计图像目录",
            is_directory=True,
        )
        self.l_edit = self._add_path_row(
            form,
            "标签目录",
            "选择对应 YOLO 标签目录",
            is_directory=True,
        )
        root.addLayout(form)

        thresholds = QHBoxLayout()
        thresholds.addWidget(QLabel("置信度"))
        self.conf_spn = self._create_threshold_spin(
            self.settings.confidence_threshold
        )
        thresholds.addWidget(self.conf_spn)
        thresholds.addSpacing(12)
        thresholds.addWidget(QLabel("位移 IoU"))
        self.iou_spn = self._create_threshold_spin(
            self.settings.iou_shift_threshold
        )
        thresholds.addWidget(self.iou_spn)
        thresholds.addStretch()
        root.addLayout(thresholds)

        self.btn_run = QPushButton("开始审计")
        self.btn_run.setObjectName("BtnSuccess")
        self.btn_run.clicked.connect(self._run)
        root.addWidget(self.btn_run)

        self.log_txt = QTextEdit()
        self.log_txt.setReadOnly(True)
        self.log_txt.setObjectName("CleanerLogDisplay")
        root.addWidget(self.log_txt, 1)

    @staticmethod
    def _create_threshold_spin(value: float) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(0.0, 1.0)
        spin.setDecimals(2)
        spin.setSingleStep(0.05)
        spin.setValue(value)
        return spin

    def _add_path_row(
        self,
        form: QFormLayout,
        label: str,
        placeholder: str,
        *,
        is_directory: bool,
    ) -> QLineEdit:
        container = QHBoxLayout()
        edit = QLineEdit()
        edit.setPlaceholderText(placeholder)
        container.addWidget(edit, 1)
        browse = QPushButton("浏览")
        browse.setObjectName("BtnSecondary")
        browse.clicked.connect(
            lambda: self._pick_path(edit, is_directory=is_directory)
        )
        container.addWidget(browse)
        form.addRow(label, container)
        return edit

    def _pick_path(self, edit: QLineEdit, *, is_directory: bool) -> None:
        if is_directory:
            selected = QFileDialog.getExistingDirectory(self, "选择文件夹")
        else:
            selected, _filter = QFileDialog.getOpenFileName(
                self,
                "选择教师模型",
                "",
                "YOLO models (*.pt);;All files (*)",
            )
        if selected:
            edit.setText(selected)

    def _validated_paths(self) -> tuple[str, str, str] | None:
        teacher_path = Path(self.t_edit.text().strip()).expanduser()
        image_dir = Path(self.i_edit.text().strip()).expanduser()
        label_dir = Path(self.l_edit.text().strip()).expanduser()
        if not teacher_path.is_file():
            QMessageBox.warning(self, "路径无效", "请选择有效的教师模型文件。")
            return None
        if not image_dir.is_dir():
            QMessageBox.warning(self, "路径无效", "请选择有效的图像目录。")
            return None
        if not label_dir.is_dir():
            QMessageBox.warning(self, "路径无效", "请选择有效的标签目录。")
            return None
        return str(teacher_path), str(image_dir), str(label_dir)

    def _run(self) -> None:
        if self.thread_cln is not None and self.thread_cln.isRunning():
            return
        paths = self._validated_paths()
        if paths is None:
            return

        self.btn_run.setEnabled(False)
        self.log_txt.clear()
        teacher_path, image_dir, label_dir = paths
        thread = _CleanThread(
            teacher_path,
            image_dir,
            label_dir,
            self.conf_spn.value(),
            self.iou_spn.value(),
            self.settings,
            parent=self,
        )
        self.thread_cln = thread
        thread.log_msg.connect(self.log_txt.append)
        thread.result_ready.connect(self._show_result)
        thread.failed.connect(self._show_failure)
        thread.finished.connect(lambda: self._on_thread_finished(thread))
        thread.finished.connect(thread.deleteLater)
        thread.start()

    def _show_result(self, result: dict) -> None:
        self.log_txt.append("\n" + "=" * 44)
        if result.get("cancelled"):
            self.log_txt.append("审计已取消，以下为取消前统计。")
        else:
            self.log_txt.append("审计完成")
        self.log_txt.append(
            f"疑似漏标: {int(result.get('missing_labels', 0))}"
        )
        self.log_txt.append(
            f"边界偏移: {int(result.get('bounding_shift', 0))}"
        )
        self.log_txt.append(
            f"类别混淆: {int(result.get('class_confusion', 0))}"
        )
        self.log_txt.append(
            "处理图像: "
            f"{int(result.get('processed_images', 0))}/"
            f"{int(result.get('total_images', 0))}"
        )
        self.log_txt.append(
            f"跳过图像: {int(result.get('skipped_images', 0))}"
        )
        self.log_txt.append("=" * 44)

    def _show_failure(self, message: str) -> None:
        self.log_txt.append(f"错误详情: {message}")

    def _on_thread_finished(self, thread: _CleanThread) -> None:
        self.btn_run.setEnabled(True)
        if self.thread_cln is thread:
            self.thread_cln = None

    def closeEvent(self, event: QCloseEvent) -> None:
        thread = self.thread_cln
        if thread is not None and thread.isRunning():
            thread.requestInterruption()
            if not thread.wait(self.settings.shutdown_timeout_ms):
                self.log_txt.append("正在等待当前模型推理结束，请稍后再关闭。")
                event.ignore()
                return
        super().closeEvent(event)


__all__ = ["LabelCleanerDialog"]
