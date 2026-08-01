#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
半监督伪标签提纯引擎 (Pseudo-Label Dialog)
此对话框允许用户选择强大的教师模型来自动为主目录下的海量图像生成高置信度 YOLO 伪标签。
"""

import logging
from pathlib import Path

from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QDialog,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QLineEdit,
    QFileDialog,
    QSpinBox,
    QDoubleSpinBox,
    QTextEdit,
    QMessageBox,
)

from yolov8.gui.widgets.background_thread_lifecycle import (
    delete_thread_later,
    shutdown_thread,
)
from yolov8.gui.widgets.gui_defaults import get_gui_int_default
from yolov8.gui.widgets.ui_components import primary_button, warning_button
from yolov8.utils.ai.active_learning_config import ActiveLearningSettings


class _SignalLogHandler(logging.Handler):
    """Forward pseudo-label logs to the owning worker without altering loggers."""

    def __init__(self, signal: Signal) -> None:
        super().__init__(level=logging.INFO)
        self._signal = signal

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self._signal.emit(self.format(record))
        except RuntimeError:
            return


class _PseudoLabelThread(QThread):
    log_msg = Signal(str)
    result_ready = Signal(dict)
    cancelled = Signal(dict)
    error_occurred = Signal(str)

    def __init__(
        self,
        model_path: str,
        img_dir: str,
        out_dir: str,
        conf: float,
        min_area: int,
        margin: int,
        parent=None,
    ):
        super().__init__(parent)
        self.model_path = model_path
        self.img_dir = img_dir
        self.out_dir = out_dir if out_dir else None
        self.conf = conf
        self.min_area = min_area
        self.margin = margin

    def request_stop(self) -> None:
        self.requestInterruption()

    def run(self) -> None:
        logger = logging.getLogger("yolov8.data.pseudo_labeler")
        handler = _SignalLogHandler(self.log_msg)
        handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
        logger.addHandler(handler)
        labeler = None
        try:
            from yolov8.data.pseudo_labeler import PseudoLabeler

            labeler = PseudoLabeler(self.model_path)
            result = labeler.generate_yolo_labels(
                unlabeled_dir=self.img_dir,
                output_labels_dir=self.out_dir,
                conf_thres=self.conf,
                min_box_area=self.min_area,
                ignore_edge_margin=self.margin,
                should_cancel=self.isInterruptionRequested,
            )
            if self.isInterruptionRequested() or result.get("cancelled"):
                self.cancelled.emit(result)
            else:
                self.result_ready.emit(result)
        except Exception as exc:
            if self.isInterruptionRequested():
                self.cancelled.emit({})
            else:
                self.error_occurred.emit(str(exc))
        finally:
            close = getattr(labeler, "close", None)
            if callable(close):
                close()
            logger.removeHandler(handler)


class PseudoLabelDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.settings = ActiveLearningSettings.from_config()
        self.t: _PseudoLabelThread | None = None
        self.setWindowTitle("🏷️ 半监督伪打标与提纯引擎")
        self.resize(650, 480)
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(10)

        # Paths
        self._add_path_row(
            root, "教师模型 (Teacher):", "_model_path", "选择 YOLO 模型 (.pt/.engine)"
        )
        self._add_path_row(
            root, "无标签图库 (Unlabeled):", "_img_dir", "选择图片目录", is_dir=True
        )
        self._add_path_row(
            root,
            "输出标签目录 (可选):",
            "_out_dir",
            "留空则在同一级创建 pseudo_labels",
            is_dir=True,
        )

        # Thresholds
        h1 = QHBoxLayout()
        h1.addWidget(QLabel("置信度防线 (Conf):"))
        self._conf_spn = QDoubleSpinBox()
        self._conf_spn.setRange(0.1, 1.0)
        self._conf_spn.setValue(self.settings.pseudo_conf_threshold)
        self._conf_spn.setSingleStep(0.05)
        h1.addWidget(self._conf_spn)

        h1.addWidget(QLabel("  最小区域 (Pixels):"))
        self._area_spn = QSpinBox()
        self._area_spn.setRange(0, 10000)
        self._area_spn.setValue(self.settings.min_box_area)
        self._area_spn.setSingleStep(100)
        h1.addWidget(self._area_spn)

        h1.addWidget(QLabel("  边缘忽略边距:"))
        self._margin_spn = QSpinBox()
        self._margin_spn.setRange(0, 500)
        self._margin_spn.setValue(
            self.settings.pseudo_label_ignore_edge_margin
        )
        h1.addWidget(self._margin_spn)
        h1.addStretch()
        root.addLayout(h1)

        action_row = QHBoxLayout()
        self.btn_run = primary_button("生成高配伪标签库")
        self.btn_run.clicked.connect(self._on_run)
        action_row.addWidget(self.btn_run)
        self.btn_cancel = warning_button("取消任务")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._on_cancel)
        action_row.addWidget(self.btn_cancel)
        action_row.addStretch()
        root.addLayout(action_row)

        # Log
        self.log_txt = QTextEdit()
        self.log_txt.setReadOnly(True)
        self.log_txt.setObjectName("CodeDisplay")
        root.addWidget(self.log_txt)

    def _add_path_row(
        self,
        layout,
        label: str,
        attr: str,
        placeholder: str,
        is_dir: bool = False,
    ) -> None:
        row = QHBoxLayout()
        row.addWidget(QLabel(label))
        edit = QLineEdit()
        edit.setPlaceholderText(placeholder)
        setattr(self, attr, edit)
        row.addWidget(edit)
        btn = QPushButton("浏览")
        btn.setObjectName("BtnSecondary")

        def _pick() -> None:
            if is_dir:
                p = QFileDialog.getExistingDirectory(self, "选择文件夹")
            else:
                p, _ = QFileDialog.getOpenFileName(self, "选择文件")
            if p:
                edit.setText(p)

        btn.clicked.connect(_pick)
        row.addWidget(btn)
        layout.addLayout(row)

    def _on_run(self) -> None:
        if self.t is not None and self.t.isRunning():
            return
        model_path = Path(self._model_path.text().strip())
        image_dir = Path(self._img_dir.text().strip())
        if not model_path.is_file():
            QMessageBox.warning(self, "路径无效", "请选择有效的教师模型文件。")
            return
        if not image_dir.is_dir():
            QMessageBox.warning(self, "路径无效", "请选择有效的无标签图库目录。")
            return

        self._set_running(True)
        self.log_txt.clear()
        self.log_txt.append("=> 初始化伪标签提纯引擎...")

        thread = _PseudoLabelThread(
            str(model_path),
            str(image_dir),
            self._out_dir.text(),
            self._conf_spn.value(),
            self._area_spn.value(),
            self._margin_spn.value(),
            parent=self,
        )
        self.t = thread
        thread.log_msg.connect(self.log_txt.append)
        thread.error_occurred.connect(self._on_error)
        thread.result_ready.connect(self._on_result)
        thread.cancelled.connect(self._on_cancelled)
        thread.finished.connect(lambda: self._on_finished(thread))
        thread.finished.connect(thread.deleteLater)
        thread.start()

    def _set_running(self, running: bool) -> None:
        self.btn_run.setEnabled(not running)
        self.btn_cancel.setEnabled(running)

    def _on_cancel(self) -> None:
        thread = self.t
        if thread is None or not thread.isRunning():
            return
        thread.request_stop()
        self.btn_cancel.setEnabled(False)
        self.log_txt.append("正在取消，将在当前图像推理完成后停止...")

    def _on_result(self, result: dict) -> None:
        self.log_txt.append(
            "\n任务成功结束。\n"
            f"生成成功件数: {int(result.get('success', 0))}\n"
            "提纯/过滤无效件数: "
            f"{int(result.get('empty_or_filtered', 0))}\n"
            f"位置: {result.get('output_dir', '-')}"
        )

    def _on_cancelled(self, result: dict) -> None:
        self.log_txt.append(
            "\n任务已取消。\n"
            f"取消前生成件数: {int(result.get('success', 0))}\n"
            f"取消前过滤件数: {int(result.get('empty_or_filtered', 0))}"
        )

    def _on_error(self, message: str) -> None:
        self.log_txt.append(f"[致命错误] {message}")

    def _on_finished(self, thread: _PseudoLabelThread) -> None:
        if self.t is thread:
            self.t = None
        self._set_running(False)

    def shutdown_background_tasks(self, timeout_ms: int | None = None) -> bool:
        thread = self.t
        if thread is None:
            return True
        if timeout_ms is None:
            timeout_ms = get_gui_int_default(
                "pseudo_label_dialog.background_thread_shutdown_timeout_ms"
            )
        if not shutdown_thread(thread, timeout_ms):
            return False
        if self.t is thread:
            self.t = None
        delete_thread_later(thread)
        return True

    def reject(self) -> None:
        if not self.shutdown_background_tasks():
            self.log_txt.append("任务仍在停止，请稍后再次关闭。")
            return
        super().reject()

    def closeEvent(self, event: QCloseEvent) -> None:
        if not self.shutdown_background_tasks():
            self.log_txt.append("任务仍在停止，请稍后再次关闭。")
            event.ignore()
            return
        super().closeEvent(event)


__all__ = [
    "PseudoLabelDialog",
    "_PseudoLabelThread",
    "_SignalLogHandler",
]
