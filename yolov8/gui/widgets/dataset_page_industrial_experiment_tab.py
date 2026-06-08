#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Industrial defect experiment entry tab for DatasetPage."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from yolov8.config.config_utils import GUIConfigManager
from yolov8.experiments.industrial_service import IndustrialExperimentService
from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.gui.widgets.ui_components import (
    create_log_text_edit,
    muted_label,
    primary_button,
    secondary_button,
    section_title,
)
from yolov8.utils.config import get_config_manager


def _gui_config() -> GUIConfigManager:
    return GUIConfigManager()


def _industrial_service() -> IndustrialExperimentService:
    return IndustrialExperimentService(get_config_manager())


def _configured_dataset_name() -> str:
    try:
        return str(_gui_config().get("experiments.industrial_defect.default_dataset_name", "") or "")
    except Exception:
        return ""


def _default_data_config_path() -> str:
    try:
        service = _industrial_service()
        dataset_name = _configured_dataset_name()
    except Exception:
        return ""
    if not dataset_name:
        return ""
    return str(service.settings.dataset_root / dataset_name / "data.yaml")


def _as_json(value: Any) -> str:
    if hasattr(value, "to_dict"):
        value = value.to_dict()
    elif is_dataclass(value):
        value = asdict(value)
    return json.dumps(value, ensure_ascii=False, indent=2, default=str)


def _build_path_picker(
    self,
    edit: QLineEdit,
    *,
    title: str,
    file_filter: str,
) -> QPushButton:
    button = secondary_button("浏览", width=64, parent=self)

    def _pick() -> None:
        path, _ = QFileDialog.getOpenFileName(self, title, "", file_filter)
        if path:
            edit.setText(path)

    button.clicked.connect(_pick)
    return button


def _build_dir_picker(self, edit: QLineEdit, *, title: str) -> QPushButton:
    button = secondary_button("浏览", width=64, parent=self)

    def _pick() -> None:
        path = QFileDialog.getExistingDirectory(self, title)
        if path:
            edit.setText(path)

    button.clicked.connect(_pick)
    return button


def _append_industrial_log(self, message: str) -> None:
    log = getattr(self, "_industrial_exp_log", None)
    if log is not None:
        log.append(message)


def _run_industrial_action(self, title: str, action) -> None:
    try:
        result = action()
    except Exception as exc:
        _append_industrial_log(self, f"{title}失败：{exc}")
        ToastNotification.show_message(f"{title}失败：{str(exc)[:40]}", level="ERROR")
        return
    _append_industrial_log(self, f"{title}完成")
    if result is not None:
        _append_industrial_log(self, _as_json(result))
    ToastNotification.show_message(f"{title}完成", level="OK")


def _build_industrial_experiment_tab(self) -> QWidget:
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(10, 10, 10, 10)
    layout.setSpacing(10)

    header = QHBoxLayout()
    header.addWidget(section_title("工业缺陷实验闭环", parent=widget))
    header.addStretch()
    open_reports_button = secondary_button("打开报告目录", width=112, parent=widget)
    open_reports_button.clicked.connect(self._industrial_open_reports)
    header.addWidget(open_reports_button)
    layout.addLayout(header)

    layout.addWidget(
        muted_label(
            "用同一套服务层完成数据集初始化、校验、版本快照、评估记录和实验对比汇总。",
            word_wrap=True,
            parent=widget,
        )
    )

    dataset_row = QHBoxLayout()
    dataset_row.setSpacing(8)
    dataset_row.addWidget(QLabel("数据集", widget))
    self._industrial_dataset_name_edit = QLineEdit(widget)
    self._industrial_dataset_name_edit.setText(_configured_dataset_name())
    dataset_row.addWidget(self._industrial_dataset_name_edit, 1)
    init_button = primary_button("初始化", width=82, parent=widget)
    init_button.clicked.connect(self._industrial_init_dataset)
    dataset_row.addWidget(init_button)
    layout.addLayout(dataset_row)

    data_row = QHBoxLayout()
    data_row.setSpacing(8)
    data_row.addWidget(QLabel("data.yaml", widget))
    self._industrial_data_edit = QLineEdit(widget)
    self._industrial_data_edit.setText(_default_data_config_path())
    data_row.addWidget(self._industrial_data_edit, 1)
    data_row.addWidget(
        _build_path_picker(
            self,
            self._industrial_data_edit,
            title="选择 data.yaml",
            file_filter="YAML 文件 (*.yaml *.yml)",
        )
    )
    validate_button = primary_button("校验", width=72, parent=widget)
    validate_button.clicked.connect(self._industrial_validate_dataset)
    data_row.addWidget(validate_button)
    snapshot_button = secondary_button("快照", width=72, parent=widget)
    snapshot_button.clicked.connect(self._industrial_snapshot_dataset)
    data_row.addWidget(snapshot_button)
    layout.addLayout(data_row)

    eval_row = QHBoxLayout()
    eval_row.setSpacing(8)
    eval_row.addWidget(QLabel("评估", widget))
    self._industrial_run_edit = QLineEdit(widget)
    self._industrial_run_edit.setPlaceholderText("run name")
    eval_row.addWidget(self._industrial_run_edit, 1)
    self._industrial_model_edit = QLineEdit(widget)
    self._industrial_model_edit.setPlaceholderText("model weights")
    eval_row.addWidget(self._industrial_model_edit, 2)
    eval_row.addWidget(
        _build_path_picker(
            self,
            self._industrial_model_edit,
            title="选择模型权重",
            file_filter="模型权重 (*.pt *.onnx *.engine);;所有文件 (*)",
        )
    )
    eval_button = primary_button("评估", width=72, parent=widget)
    eval_button.clicked.connect(self._industrial_eval_run)
    eval_row.addWidget(eval_button)
    layout.addLayout(eval_row)

    pred_row = QHBoxLayout()
    pred_row.setSpacing(8)
    pred_row.addWidget(QLabel("预测标签", widget))
    self._industrial_pred_labels_edit = QLineEdit(widget)
    pred_row.addWidget(self._industrial_pred_labels_edit, 1)
    pred_row.addWidget(_build_dir_picker(self, self._industrial_pred_labels_edit, title="选择预测标签目录"))
    layout.addLayout(pred_row)

    summary_row = QHBoxLayout()
    summary_row.setSpacing(8)
    summary_row.addWidget(QLabel("汇总 runs", widget))
    self._industrial_summary_runs_edit = QLineEdit(widget)
    self._industrial_summary_runs_edit.setPlaceholderText("baseline_yolov8n complex_yolov8n improved_aug_yolov8n")
    summary_row.addWidget(self._industrial_summary_runs_edit, 1)
    summarize_button = primary_button("汇总", width=72, parent=widget)
    summarize_button.clicked.connect(self._industrial_summarize_runs)
    summary_row.addWidget(summarize_button)
    layout.addLayout(summary_row)

    self._industrial_exp_status = muted_label("", parent=widget)
    layout.addWidget(self._industrial_exp_status)
    self._industrial_exp_log = create_log_text_edit(parent=widget)
    self._industrial_exp_log.setMinimumHeight(180)
    layout.addWidget(self._industrial_exp_log, 1)

    self._industrial_refresh_status()
    return widget


def _industrial_refresh_status(self) -> None:
    try:
        settings = _industrial_service().settings
        text = (
            f"数据根目录：{settings.dataset_root} | "
            f"报告目录：{settings.reports_dir} | "
            f"IoU：{settings.iou_threshold}"
        )
    except Exception as exc:
        text = f"工业实验配置不可用：{exc}"
    if hasattr(self, "_industrial_exp_status"):
        self._industrial_exp_status.setText(text)


def _industrial_init_dataset(self) -> None:
    dataset_name = self._industrial_dataset_name_edit.text().strip()

    def _action():
        result = _industrial_service().init_dataset(dataset_name)
        self._industrial_data_edit.setText(str(result.data_yaml))
        return result

    _run_industrial_action(self, "初始化数据集", _action)


def _industrial_validate_dataset(self) -> None:
    data_config = self._industrial_data_edit.text().strip()

    def _action():
        return _industrial_service().validate_dataset(data_config).to_dict()

    _run_industrial_action(self, "校验数据集", _action)


def _industrial_snapshot_dataset(self) -> None:
    data_config = self._industrial_data_edit.text().strip()

    def _action():
        return _industrial_service().snapshot_dataset(data_config)

    _run_industrial_action(self, "创建数据快照", _action)


def _industrial_eval_run(self) -> None:
    run_name = self._industrial_run_edit.text().strip()
    model_path = self._industrial_model_edit.text().strip()
    data_config = self._industrial_data_edit.text().strip()
    pred_labels = self._industrial_pred_labels_edit.text().strip() or None

    def _action():
        record = _industrial_service().evaluate_run(
            run_name=run_name,
            model_path=model_path,
            data_config=data_config,
            prediction_labels_dir=pred_labels,
        )
        return record.to_dict()

    _run_industrial_action(self, "评估实验", _action)


def _industrial_summarize_runs(self) -> None:
    run_names = [
        item
        for item in re.split(r"[\s,;]+", self._industrial_summary_runs_edit.text().strip())
        if item
    ]

    def _action():
        bundle = _industrial_service().summarize_runs(run_names)
        return bundle

    _run_industrial_action(self, "汇总实验", _action)


def _industrial_open_reports(self) -> None:
    reports_dir = _industrial_service().settings.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)
    if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(reports_dir).resolve()))):
        ToastNotification.show_message(f"报告目录：{reports_dir}", level="INFO")


def install_dataset_page_industrial_experiment_tab(dataset_page_cls) -> None:
    """Attach the industrial experiment tab to DatasetPage."""
    for func in (
        _build_industrial_experiment_tab,
        _industrial_refresh_status,
        _industrial_init_dataset,
        _industrial_validate_dataset,
        _industrial_snapshot_dataset,
        _industrial_eval_run,
        _industrial_summarize_runs,
        _industrial_open_reports,
    ):
        setattr(dataset_page_cls, func.__name__, func)


__all__ = ["install_dataset_page_industrial_experiment_tab"]
