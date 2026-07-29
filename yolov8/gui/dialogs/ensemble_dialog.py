"""PySide6 dialog for multi-model detection fusion."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import Qt
from PySide6.QtGui import QCloseEvent, QImage, QPixmap, QResizeEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QStyle,
    QVBoxLayout,
)

from yolov8.gui.dialogs.ensemble_dialog_worker import EnsembleInferenceThread
from yolov8.utils.config import get_config_manager
from yolov8.utils.inference_config import build_inference_params
from yolov8.utils.model.advanced_ensemble_config import AdvancedEnsembleSettings


_MODEL_FILTER = "模型文件 (*.pt *.onnx *.engine *.torchscript);;所有文件 (*)"
_IMAGE_FILTER = "图像文件 (*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp);;所有文件 (*)"


class HybridEnsembleDialog(QDialog):
    def __init__(
        self,
        parent: Any = None,
        *,
        config_manager: Any | None = None,
        thread_factory: Callable[..., EnsembleInferenceThread] = EnsembleInferenceThread,
    ) -> None:
        super().__init__(parent)
        self._config = (
            get_config_manager() if config_manager is None else config_manager
        )
        self._settings = AdvancedEnsembleSettings.from_config(self._config)
        self._thread_factory = thread_factory
        self._thread: EnsembleInferenceThread | None = None
        self._preview_image: QImage | None = None
        self._close_when_finished = False
        self.img_path = ""

        self.setWindowTitle("多模型融合推理")
        self.resize(920, 680)
        self.setMinimumSize(760, 560)
        self._build_ui()

    def _build_ui(self) -> None:
        params = build_inference_params(self._config)
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(12)

        title = QLabel("多模型融合推理")
        title.setObjectName("DialogTitle")
        root.addWidget(title)

        model_header = QHBoxLayout()
        model_header.addWidget(QLabel("模型阵列"))
        self.model_count_label = QLabel("0 个模型")
        self.model_count_label.setObjectName("MutedText")
        model_header.addWidget(self.model_count_label)
        model_header.addStretch()
        root.addLayout(model_header)

        model_row = QHBoxLayout()
        model_row.setSpacing(10)
        self.model_list = QListWidget()
        self.model_list.setObjectName("EnsembleModelList")
        self.model_list.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection
        )
        self.model_list.setMinimumHeight(112)
        model_row.addWidget(self.model_list, 1)

        model_actions = QVBoxLayout()
        self.btn_add = QPushButton("添加模型")
        self.btn_add.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_DialogOpenButton)
        )
        self.btn_add.clicked.connect(self._add_model)
        model_actions.addWidget(self.btn_add)
        self.btn_remove = QPushButton("移除选中")
        self.btn_remove.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_DialogDiscardButton)
        )
        self.btn_remove.clicked.connect(self._rm_model)
        model_actions.addWidget(self.btn_remove)
        model_actions.addStretch()
        model_row.addLayout(model_actions)
        root.addLayout(model_row)

        image_row = QHBoxLayout()
        image_row.addWidget(QLabel("测试图像"))
        self.img_lbl = QLabel("未选择")
        self.img_lbl.setObjectName("MutedText")
        self.img_lbl.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        image_row.addWidget(self.img_lbl, 1)
        self.btn_image = QPushButton("选择图像")
        self.btn_image.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_FileIcon)
        )
        self.btn_image.clicked.connect(self._pick_img)
        image_row.addWidget(self.btn_image)
        root.addLayout(image_row)

        parameter_row = QHBoxLayout()
        parameter_row.setSpacing(8)
        parameter_row.addWidget(QLabel("融合方式"))
        self.fusion_method = QComboBox()
        self.fusion_method.addItem("共识融合", "stacking")
        self.fusion_method.addItem("坐标融合", "blending")
        self.fusion_method.addItem("学习权重", "weighted_learning")
        self.fusion_method.addItem("动态权重", "dynamic")
        default_index = self.fusion_method.findData(
            self._settings.default_fusion_method
        )
        self.fusion_method.setCurrentIndex(max(0, default_index))
        parameter_row.addWidget(self.fusion_method)

        parameter_row.addWidget(QLabel("置信度"))
        self.conf = QDoubleSpinBox()
        self.conf.setRange(0.0, 1.0)
        self.conf.setDecimals(2)
        self.conf.setSingleStep(0.05)
        self.conf.setValue(float(params["conf"]))
        parameter_row.addWidget(self.conf)

        parameter_row.addWidget(QLabel("IoU"))
        self.iou = QDoubleSpinBox()
        self.iou.setRange(0.0, 1.0)
        self.iou.setDecimals(2)
        self.iou.setSingleStep(0.05)
        self.iou.setValue(float(params["iou"]))
        parameter_row.addWidget(self.iou)
        parameter_row.addStretch()

        self.btn_run = QPushButton("开始融合")
        self.btn_run.setObjectName("BtnPrimary")
        self.btn_run.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay)
        )
        self.btn_run.clicked.connect(self._run)
        parameter_row.addWidget(self.btn_run)
        root.addLayout(parameter_row)

        self.canvas = QLabel("尚无推理结果")
        self.canvas.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.canvas.setObjectName("EnsembleCanvas")
        self.canvas.setMinimumHeight(320)
        self.canvas.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        root.addWidget(self.canvas, 1)

        self.status_label = QLabel("待运行")
        self.status_label.setObjectName("MutedText")
        root.addWidget(self.status_label)

    def _model_paths(self) -> list[str]:
        return [
            str(self.model_list.item(index).data(Qt.ItemDataRole.UserRole))
            for index in range(self.model_list.count())
        ]

    def _add_model(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "选择模型文件",
            "",
            _MODEL_FILTER,
        )
        known = {os.path.normcase(path) for path in self._model_paths()}
        for raw_path in paths:
            path = str(Path(raw_path).expanduser().resolve())
            identity = os.path.normcase(path)
            if identity in known:
                continue
            item = QListWidgetItem(Path(path).name)
            item.setData(Qt.ItemDataRole.UserRole, path)
            item.setToolTip(path)
            self.model_list.addItem(item)
            known.add(identity)
        self._update_model_count()

    def _rm_model(self) -> None:
        rows = sorted(
            {self.model_list.row(item) for item in self.model_list.selectedItems()},
            reverse=True,
        )
        for row in rows:
            self.model_list.takeItem(row)
        self._update_model_count()

    def _update_model_count(self) -> None:
        self.model_count_label.setText(f"{self.model_list.count()} 个模型")

    def _pick_img(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择测试图像",
            "",
            _IMAGE_FILTER,
        )
        if path:
            self.img_path = str(Path(path).expanduser().resolve())
            self.img_lbl.setText(Path(self.img_path).name)
            self.img_lbl.setToolTip(self.img_path)

    def _run(self) -> None:
        if self._thread is not None and self._thread.isRunning():
            return
        model_paths = self._model_paths()
        if len(model_paths) < self._settings.min_models:
            QMessageBox.warning(
                self,
                "模型不足",
                f"至少需要 {self._settings.min_models} 个不同模型。",
            )
            return
        missing_models = [path for path in model_paths if not Path(path).is_file()]
        if missing_models:
            QMessageBox.warning(self, "模型不可用", "模型文件已被移动或删除。")
            return
        if not self.img_path or not Path(self.img_path).is_file():
            QMessageBox.warning(self, "图像不可用", "请选择有效的测试图像。")
            return

        method = str(self.fusion_method.currentData())
        self._set_busy(True)
        self.canvas.setPixmap(QPixmap())
        self.canvas.setText("正在执行多模型融合推理...")
        self.status_label.setText("模型加载与推理中")
        self._thread = self._thread_factory(
            model_paths,
            self.img_path,
            self.iou.value(),
            self.conf.value(),
            method,
            self,
        )
        self._thread.result_ready.connect(self._on_result)
        self._thread.error_occurred.connect(self._on_error)
        self._thread.finished.connect(self._on_finished)
        self._thread.start()

    def _set_busy(self, busy: bool) -> None:
        self.btn_run.setEnabled(not busy)
        self.btn_add.setEnabled(not busy)
        self.btn_remove.setEnabled(not busy)
        self.btn_image.setEnabled(not busy)
        self.fusion_method.setEnabled(not busy)

    def _on_result(self, image: QImage, results: list[dict[str, Any]]) -> None:
        self._preview_image = image.copy()
        self._refresh_preview()
        self.status_label.setText(f"融合完成，共 {len(results)} 个目标")

    def _on_error(self, message: str) -> None:
        self.status_label.setText(f"融合失败：{message}")
        if self._preview_image is None:
            self.canvas.setPixmap(QPixmap())
            self.canvas.setText("未生成推理结果")

    def _on_finished(self) -> None:
        thread = self._thread
        self._thread = None
        self._set_busy(False)
        if thread is not None:
            thread.deleteLater()
        if self._close_when_finished:
            self._close_when_finished = False
            QDialog.reject(self)

    def _refresh_preview(self) -> None:
        if self._preview_image is None or self._preview_image.isNull():
            return
        pixmap = QPixmap.fromImage(self._preview_image)
        self.canvas.setPixmap(
            pixmap.scaled(
                self.canvas.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def _defer_close_if_busy(self) -> bool:
        if self._thread is None or not self._thread.isRunning():
            return False
        self._close_when_finished = True
        self._thread.requestInterruption()
        self._set_busy(True)
        self.status_label.setText("正在结束推理并释放模型")
        return True

    def reject(self) -> None:
        if not self._defer_close_if_busy():
            super().reject()

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._defer_close_if_busy():
            event.ignore()
            return
        super().closeEvent(event)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._refresh_preview()


_EnsembleThread = EnsembleInferenceThread

__all__ = ["HybridEnsembleDialog"]
