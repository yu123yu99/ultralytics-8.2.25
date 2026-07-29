"""PySide dialog for evidence-based image distribution drift monitoring."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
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
    QTextEdit,
    QVBoxLayout,
)

from yolov8.data.drift_config import DriftSettings
from yolov8.data.drift_tracker import DriftAnalysisCancelled, DriftTracker
from yolov8.gui.widgets.operation_status import (
    STATUS_ERROR,
    STATUS_RUNNING,
    STATUS_SUCCESS,
    STATUS_WARNING,
    set_status_label,
)
from yolov8.gui.widgets.ui_components import (
    muted_label,
    primary_button,
    secondary_button,
    section_title,
)


_METRIC_LABELS = {
    "jensen_shannon_distance": "Jensen-Shannon 距离",
    "hellinger_distance": "Hellinger 距离",
    "symmetric_kl_divergence": "对称 KL 散度",
    "population_stability_index": "群体稳定性指标",
}


class _DriftThread(QThread):
    log_msg = Signal(str)
    result_ready = Signal(dict)
    error_occurred = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        operation: str,
        src_dir: str = "",
        tgt_dir: str = "",
        overwrite_baseline: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.operation = operation
        self.src_dir = src_dir
        self.tgt_dir = tgt_dir
        self.overwrite_baseline = overwrite_baseline

    def run(self) -> None:
        try:
            tracker = DriftTracker()
            if self.operation == "create_baseline":
                self.log_msg.emit("正在提取源域证据并校准漂移阈值...")
                result = tracker.create_baseline(
                    self.src_dir,
                    overwrite=self.overwrite_baseline,
                    should_cancel=self.isInterruptionRequested,
                )
                result["operation"] = self.operation
            elif self.operation == "compare_baseline":
                self.log_msg.emit("正在加载已存基线并分析目标域证据...")
                result = tracker.compare_to_baseline(
                    self.tgt_dir,
                    should_cancel=self.isInterruptionRequested,
                )
                result["operation"] = self.operation
            else:
                self.log_msg.emit("正在分析源域图像分布...")
                self.log_msg.emit("随后将分析目标域并执行对称分布比较...")
                result = tracker.monitor_directories(
                    self.src_dir,
                    self.tgt_dir,
                    should_cancel=self.isInterruptionRequested,
                )
                result["operation"] = "compare"
            if self.isInterruptionRequested():
                self.cancelled.emit()
                return
            self.result_ready.emit(result)
        except DriftAnalysisCancelled:
            self.cancelled.emit()
        except Exception as exc:
            self.error_occurred.emit(str(exc))


class DriftTrackerDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.settings = DriftSettings.from_config()
        self.t: _DriftThread | None = None
        self.setWindowTitle("数据分布漂移监测")
        self.resize(self.settings.ui_width, self.settings.ui_height)
        self.setMinimumSize(
            self.settings.ui_min_width,
            self.settings.ui_min_height,
        )
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(12)

        root.addWidget(section_title("数据分布漂移监测", self))

        path_frame = QFrame(self)
        path_frame.setObjectName("FormSurface")
        path_layout = QGridLayout(path_frame)
        path_layout.setContentsMargins(0, 8, 0, 8)
        path_layout.setHorizontalSpacing(10)
        path_layout.setVerticalSpacing(10)
        self.src_edit = self._add_dir_row(
            path_layout,
            0,
            "源域目录",
            "训练集或已验证的参考图像目录",
        )
        self.tgt_edit = self._add_dir_row(
            path_layout,
            1,
            "目标域目录",
            "生产回流或待检查的图像目录",
        )
        root.addWidget(path_frame)

        action_row = QHBoxLayout()
        action_row.setSpacing(8)
        self.btn_run = primary_button("比较目录", parent=self)
        self.btn_run.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay)
        )
        self.btn_run.clicked.connect(self._run)
        action_row.addWidget(self.btn_run)

        self.btn_save_baseline = secondary_button("保存源域基线", parent=self)
        self.btn_save_baseline.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_DialogSaveButton)
        )
        self.btn_save_baseline.clicked.connect(self._create_baseline)
        action_row.addWidget(self.btn_save_baseline)

        self.btn_compare_baseline = secondary_button("检查已存基线", parent=self)
        self.btn_compare_baseline.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_FileDialogDetailedView)
        )
        self.btn_compare_baseline.clicked.connect(self._compare_baseline)
        action_row.addWidget(self.btn_compare_baseline)

        self.btn_cancel = QPushButton(self)
        self.btn_cancel.setObjectName("BtnSecondary")
        self.btn_cancel.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_DialogCancelButton)
        )
        self.btn_cancel.setToolTip("取消当前分析")
        self.btn_cancel.setAccessibleName("取消当前分析")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._cancel)
        action_row.addWidget(self.btn_cancel)
        action_row.addStretch()
        root.addLayout(action_row)

        self.progress = QProgressBar(self)
        self.progress.setObjectName("DriftProgress")
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.hide()
        root.addWidget(self.progress)

        summary = QFrame(self)
        summary.setObjectName("MetricsStrip")
        summary_layout = QGridLayout(summary)
        summary_layout.setContentsMargins(0, 4, 0, 4)
        summary_layout.setHorizontalSpacing(18)
        summary_layout.setVerticalSpacing(4)
        summary_layout.setColumnStretch(0, 1)
        summary_layout.setColumnStretch(1, 1)
        summary_layout.addWidget(muted_label("状态", parent=summary), 0, 0)
        summary_layout.addWidget(muted_label("主指标", parent=summary), 0, 1)
        self.status_label = QLabel("等待分析", summary)
        self.status_label.setObjectName("MutedText")
        self.metric_label = QLabel("--", summary)
        self.threshold_label = QLabel("--", summary)
        self.coverage_label = QLabel("--", summary)
        for label in (
            self.status_label,
            self.metric_label,
            self.threshold_label,
            self.coverage_label,
        ):
            label.setWordWrap(True)
        summary_layout.addWidget(self.status_label, 1, 0)
        summary_layout.addWidget(self.metric_label, 1, 1)
        summary_layout.addWidget(muted_label("判定阈值", parent=summary), 2, 0)
        summary_layout.addWidget(muted_label("证据覆盖率", parent=summary), 2, 1)
        summary_layout.addWidget(self.threshold_label, 3, 0)
        summary_layout.addWidget(self.coverage_label, 3, 1)
        root.addWidget(summary)

        self.log_txt = QTextEdit(self)
        self.log_txt.setReadOnly(True)
        self.log_txt.setObjectName("DriftLogDisplay")
        self.log_txt.setPlaceholderText("分析证据与失败详情将在这里显示")
        root.addWidget(self.log_txt, 1)

    def _add_dir_row(
        self,
        layout: QGridLayout,
        row: int,
        label: str,
        placeholder: str,
    ) -> QLineEdit:
        layout.addWidget(QLabel(label, self), row, 0)
        edit = QLineEdit(self)
        edit.setPlaceholderText(placeholder)
        edit.setClearButtonEnabled(True)
        layout.addWidget(edit, row, 1)
        button = QPushButton(self)
        button.setObjectName("BtnSecondary")
        button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DirOpenIcon))
        button.setToolTip(f"选择{label}")
        button.setAccessibleName(f"选择{label}")
        button.clicked.connect(lambda _checked=False, field=edit: self._browse(field))
        layout.addWidget(button, row, 2)
        return edit

    def _browse(self, edit: QLineEdit) -> None:
        selected = QFileDialog.getExistingDirectory(self, "选择图像目录")
        if selected:
            edit.setText(selected)

    def _run(self) -> None:
        self._start_operation("compare")

    def _create_baseline(self) -> None:
        overwrite = False
        if self.settings.baseline_file.expanduser().is_file():
            choice = QMessageBox.question(
                self,
                "替换现有基线",
                "已存在数据漂移基线。确认使用当前源域替换吗？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if choice != QMessageBox.StandardButton.Yes:
                return
            overwrite = True
        self._start_operation("create_baseline", overwrite_baseline=overwrite)

    def _compare_baseline(self) -> None:
        self._start_operation("compare_baseline")

    def _validated_directory(self, value: str, label: str) -> str | None:
        path = Path(value.strip()).expanduser()
        if not value.strip():
            QMessageBox.warning(self, "目录未选择", f"请选择{label}。")
            return None
        if not path.is_dir():
            QMessageBox.warning(self, "目录无效", f"{label}不存在或不是文件夹。")
            return None
        return str(path.resolve())

    def _start_operation(
        self,
        operation: str,
        *,
        overwrite_baseline: bool = False,
    ) -> None:
        if self.t is not None and self.t.isRunning():
            return
        source = ""
        target = ""
        if operation in {"compare", "create_baseline"}:
            source = self._validated_directory(self.src_edit.text(), "源域目录") or ""
            if not source:
                return
        if operation in {"compare", "compare_baseline"}:
            target = self._validated_directory(self.tgt_edit.text(), "目标域目录") or ""
            if not target:
                return

        self.log_txt.clear()
        self.metric_label.setText("--")
        self.threshold_label.setText("--")
        self.coverage_label.setText("--")
        self._set_running(True)
        set_status_label(self.status_label, "正在提取证据", STATUS_RUNNING)
        self.t = _DriftThread(
            operation,
            source,
            target,
            overwrite_baseline,
            self,
        )
        self.t.log_msg.connect(self.log_txt.append)
        self.t.result_ready.connect(self._on_result)
        self.t.error_occurred.connect(self._on_error)
        self.t.cancelled.connect(self._on_cancelled)
        self.t.finished.connect(self._on_finished)
        self.t.start()

    def _set_running(self, running: bool) -> None:
        for button in (
            self.btn_run,
            self.btn_save_baseline,
            self.btn_compare_baseline,
        ):
            button.setEnabled(not running)
        self.btn_cancel.setEnabled(running)
        self.progress.setVisible(running)

    def _cancel(self) -> None:
        if self.t is not None and self.t.isRunning():
            self.t.requestInterruption()
            self.btn_cancel.setEnabled(False)
            set_status_label(self.status_label, "正在取消", STATUS_WARNING)

    def _on_result(self, result: dict) -> None:
        if result.get("operation") == "create_baseline":
            evidence = result.get("evidence", {})
            calibration = result.get("calibration", {})
            coverage = float(evidence.get("coverage", 0.0))
            self.coverage_label.setText(f"{coverage:.1%}")
            self.threshold_label.setText(
                f"{float(calibration.get('warning_threshold', 0.0)):.4f}"
            )
            self.metric_label.setText("基线已校准")
            set_status_label(self.status_label, "基线已保存", STATUS_SUCCESS)
            self.log_txt.append(f"基线文件: {result.get('baseline_file', '--')}")
            self.log_txt.append("阈值来源: " + str(calibration.get("source", "--")))
            return

        metric_name = str(result.get("primary_metric") or "")
        metric_value = float(result.get("primary_value", 0.0))
        warning_threshold = float(result.get("warning_threshold", 0.0))
        severe_threshold = float(result.get("severe_threshold", 0.0))
        source = result.get("source_evidence", {})
        target = result.get("target_evidence", {})
        source_coverage = float(source.get("coverage", 0.0))
        target_coverage = float(target.get("coverage", 0.0))
        self.metric_label.setText(
            f"{_METRIC_LABELS.get(metric_name, metric_name)} {metric_value:.4f}"
        )
        self.threshold_label.setText(
            f"预警 {warning_threshold:.4f} / 严重 {severe_threshold:.4f}"
        )
        self.coverage_label.setText(
            f"源 {source_coverage:.1%} / 目标 {target_coverage:.1%}"
        )

        level = str(result.get("level") or "unknown")
        status = str(result.get("status") or "")
        if status != "ok":
            object_name = STATUS_WARNING
            status_text = "证据不足"
        elif level == "severe":
            object_name = STATUS_ERROR
            status_text = "严重漂移"
        elif level == "moderate":
            object_name = STATUS_WARNING
            status_text = "中度漂移"
        else:
            object_name = STATUS_SUCCESS
            status_text = "分布稳定"
        set_status_label(self.status_label, status_text, object_name)

        self.log_txt.append("")
        self.log_txt.append(str(result.get("drift_assessment") or ""))
        self.log_txt.append(f"阈值来源: {result.get('threshold_source', '--')}")
        self.log_txt.append(
            "读取结果: 源域 {}/{}，目标域 {}/{}".format(
                source.get("successful_images", 0),
                source.get("sampled_images", 0),
                target.get("successful_images", 0),
                target.get("sampled_images", 0),
            )
        )
        failures = list(source.get("failures", [])) + list(target.get("failures", []))
        for failure in failures:
            self.log_txt.append(
                f"读取失败: {failure.get('path', '--')} - "
                f"{failure.get('reason', '未知错误')}"
            )
        if result.get("report_path"):
            self.log_txt.append(f"证据报告: {result['report_path']}")
        alert = result.get("alert", {})
        retrain = result.get("retrain", {})
        self.log_txt.append(f"告警状态: {alert.get('status', '未执行')}")
        self.log_txt.append(f"重训状态: {retrain.get('status', '未执行')}")

    def _on_error(self, message: str) -> None:
        set_status_label(self.status_label, "分析失败", STATUS_ERROR)
        self.log_txt.append(f"分析失败: {message}")

    def _on_cancelled(self) -> None:
        set_status_label(self.status_label, "已取消", STATUS_WARNING)
        self.log_txt.append("分析已由用户取消。")

    def _on_finished(self) -> None:
        self._set_running(False)

    def closeEvent(self, event: QCloseEvent) -> None:
        thread = self.t
        if thread is not None and thread.isRunning():
            thread.requestInterruption()
            if not thread.wait(self.settings.ui_close_wait_ms):
                set_status_label(
                    self.status_label,
                    "正在安全停止分析，请稍候",
                    STATUS_WARNING,
                )
                event.ignore()
                return
        event.accept()


__all__ = ["DriftTrackerDialog"]
