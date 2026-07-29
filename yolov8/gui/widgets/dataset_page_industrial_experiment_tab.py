#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Industrial defect experiment entry tab for DatasetPage."""

from __future__ import annotations

import csv
import json
import logging
import re
from collections.abc import Callable
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from PySide6.QtCore import QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from yolov8.config.config_utils import GUIConfigManager
from yolov8.experiments.industrial_service import IndustrialExperimentService
from yolov8.gui.widgets.gui_defaults import get_gui_int_default
from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.gui.widgets.ui_components import (
    card_frame,
    create_data_table,
    create_log_text_edit,
    muted_label,
    primary_button,
    secondary_button,
    section_title,
    set_table_empty_state,
)
from yolov8.utils.config import get_config_manager


logger = logging.getLogger(__name__)


ActionCallable = Callable[[], Any]
SuccessCallable = Callable[[Any], None]


def _industrial_default_int(key: str) -> int:
    return get_gui_int_default(f"dataset_page_industrial.{key}")


def _industrial_preview(text: object, max_chars_key: str) -> str:
    value = str(text)
    max_chars = max(1, _industrial_default_int(max_chars_key))
    if len(value) <= max_chars:
        return value
    return f"{value[:max_chars]}..."


def _industrial_duration_name(level: str) -> str:
    return {
        "OK": "success",
        "ERROR": "error",
        "WARN": "warning",
        "INFO": "info",
    }.get(str(level).upper(), "info")


def _show_industrial_toast(
    message: str, level: str, duration_name: str | None = None
) -> None:
    ToastNotification.show_message(
        message,
        level=level,
        duration_ms=_industrial_default_int(
            f"toast_{duration_name or _industrial_duration_name(level)}_duration_ms"
        ),
    )


class _IndustrialExperimentWorker(QThread):
    """Run one industrial experiment service action outside the GUI thread."""

    succeeded = Signal(str, object)
    failed = Signal(str, str)

    def __init__(self, title: str, action: ActionCallable, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._title = title
        self._action = action

    def run(self) -> None:
        try:
            result = self._action()
        except Exception as exc:  # pragma: no cover - exercised through Qt signal path
            self.failed.emit(self._title, str(exc))
            return
        self.succeeded.emit(self._title, result)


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


def _result_value(value: Any, name: str, default: Any = "") -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _as_json(value: Any) -> str:
    if hasattr(value, "to_dict"):
        value = value.to_dict()
    elif is_dataclass(value):
        value = asdict(value)
    return json.dumps(value, ensure_ascii=False, indent=2, default=str)


def _config_base_dir(config: GUIConfigManager | None = None) -> Path:
    manager = config or _gui_config()
    config_path = Path(getattr(manager, "config_path", "") or "")
    return config_path.parent if config_path.name else Path.cwd()


def _resolve_configured_path(raw_value: Any, config: GUIConfigManager | None = None) -> Path:
    path = Path(str(raw_value or "")).expanduser()
    if path.is_absolute():
        return path
    return (_config_base_dir(config) / path).resolve()


def _configured_report_dirs() -> list[Path]:
    directories: list[Path] = []
    try:
        directories.append(Path(_industrial_service().settings.reports_dir))
    except Exception as exc:
        logger.debug("Industrial service report directory is unavailable: %s", exc)
    try:
        config = _gui_config()
        smoke_reports_dir = config.get("experiments.industrial_defect.smoke.reports_dir", "")
        if smoke_reports_dir:
            directories.append(_resolve_configured_path(smoke_reports_dir, config))
    except Exception as exc:
        logger.debug("Configured industrial report directory is unavailable: %s", exc)

    unique: list[Path] = []
    seen: set[str] = set()
    for directory in directories:
        key = str(directory.resolve() if directory.exists() else directory)
        if key not in seen:
            seen.add(key)
            unique.append(directory)
    return unique


def _append_industrial_log(self, message: str) -> None:
    log = getattr(self, "_industrial_exp_log", None)
    if log is not None:
        log.append(message)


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


def _remember_industrial_button(self, button: QPushButton) -> QPushButton:
    buttons = getattr(self, "_industrial_action_buttons", None)
    if buttons is None:
        self._industrial_action_buttons = []
        buttons = self._industrial_action_buttons
    buttons.append(button)
    return button


def _industrial_set_busy(self, busy: bool, title: str = "") -> None:
    for button in getattr(self, "_industrial_action_buttons", []):
        button.setEnabled(not busy)
    status = getattr(self, "_industrial_exp_status", None)
    if status is not None and busy:
        status.setText(f"正在执行：{title}")
    elif status is not None:
        _industrial_refresh_status(self)


def _start_industrial_action(
    self,
    title: str,
    action: ActionCallable,
    *,
    on_success: SuccessCallable | None = None,
) -> None:
    worker = getattr(self, "_industrial_worker", None)
    if worker is not None and worker.isRunning():
        _show_industrial_toast("已有工业实验任务正在执行。", "WARN")
        return

    _append_industrial_log(self, f"{title}开始")
    _industrial_set_busy(self, True, title)
    worker = _IndustrialExperimentWorker(title, action, parent=self)
    self._industrial_worker = worker
    worker.succeeded.connect(lambda done_title, result: _industrial_action_succeeded(self, done_title, result, on_success))
    worker.failed.connect(lambda done_title, message: _industrial_action_failed(self, done_title, message))
    worker.finished.connect(lambda: _industrial_action_finished(self, worker))
    worker.start()


def _industrial_action_succeeded(
    self,
    title: str,
    result: Any,
    on_success: SuccessCallable | None,
) -> None:
    if on_success is not None:
        on_success(result)
    _append_industrial_log(self, f"{title}完成")
    if result is not None:
        _append_industrial_log(self, _as_json(result))
    _show_industrial_toast(f"{title}完成", "OK")


def _industrial_action_failed(self, title: str, message: str) -> None:
    _append_industrial_log(self, f"{title}失败：{message}")
    preview = _industrial_preview(message, "toast_error_message_max_chars")
    _show_industrial_toast(f"{title}失败：{preview}", "ERROR")


def _industrial_action_finished(self, worker: _IndustrialExperimentWorker) -> None:
    if getattr(self, "_industrial_worker", None) is worker:
        self._industrial_worker = None
    _industrial_set_busy(self, False)
    worker.deleteLater()


def _build_industrial_experiment_tab(self) -> QWidget:
    widget = QWidget()
    root_layout = QVBoxLayout(widget)
    root_layout.setContentsMargins(0, 0, 0, 0)
    root_layout.setSpacing(0)
    scroll_area = QScrollArea(widget)
    scroll_area.setObjectName("IndustrialExperimentScrollArea")
    scroll_area.setWidgetResizable(True)
    scroll_area.setFrameShape(QScrollArea.Shape.NoFrame)
    content = QWidget(scroll_area)
    layout = QVBoxLayout(content)
    layout.setContentsMargins(10, 10, 10, 10)
    layout.setSpacing(10)
    scroll_area.setWidget(content)
    root_layout.addWidget(scroll_area, 1)
    self._industrial_worker = None
    self._industrial_action_buttons = []

    header = QHBoxLayout()
    header.addWidget(section_title("工业缺陷实验闭环", parent=widget))
    header.addStretch()
    open_reports_button = _remember_industrial_button(
        self,
        secondary_button("打开报告目录", width=112, parent=widget),
    )
    open_reports_button.clicked.connect(self._industrial_open_reports)
    header.addWidget(open_reports_button)
    layout.addLayout(header)

    layout.addWidget(
        muted_label(
            "复用同一套服务层完成数据集初始化、MVTec 导入、校验、版本快照、评估记录和实验对比汇总。",
            word_wrap=True,
            parent=widget,
        )
    )

    data_card, data_layout = card_frame(parent=widget, margins=(10, 10, 10, 10))
    data_layout.addWidget(section_title("数据准备", parent=data_card))
    dataset_row = QHBoxLayout()
    dataset_row.setSpacing(8)
    dataset_row.addWidget(QLabel("数据集名", data_card))
    self._industrial_dataset_name_edit = QLineEdit(data_card)
    self._industrial_dataset_name_edit.setText(_configured_dataset_name())
    dataset_row.addWidget(self._industrial_dataset_name_edit, 1)
    init_button = _remember_industrial_button(self, primary_button("初始化数据集", width=104, parent=data_card))
    init_button.clicked.connect(self._industrial_init_dataset)
    dataset_row.addWidget(init_button)
    data_layout.addLayout(dataset_row)

    source_row = QHBoxLayout()
    source_row.setSpacing(8)
    source_row.addWidget(QLabel("MVTec 源目录", data_card))
    self._industrial_source_root_edit = QLineEdit(data_card)
    self._industrial_source_root_edit.setPlaceholderText("可留空，按配置从 Hugging Face 缓存/下载")
    source_row.addWidget(self._industrial_source_root_edit, 1)
    source_row.addWidget(_build_dir_picker(self, self._industrial_source_root_edit, title="选择 MVTec 源目录"))
    self._industrial_import_mvtec_button = _remember_industrial_button(
        self,
        secondary_button("导入 MVTec Smoke 数据", width=176, parent=data_card),
    )
    self._industrial_import_mvtec_button.clicked.connect(self._industrial_import_mvtec_dataset)
    source_row.addWidget(self._industrial_import_mvtec_button)
    data_layout.addLayout(source_row)

    data_row = QHBoxLayout()
    data_row.setSpacing(8)
    data_row.addWidget(QLabel("data.yaml", data_card))
    self._industrial_data_edit = QLineEdit(data_card)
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
    self._industrial_validate_button = _remember_industrial_button(
        self,
        primary_button("校验数据集", width=92, parent=data_card),
    )
    self._industrial_validate_button.clicked.connect(self._industrial_validate_dataset)
    data_row.addWidget(self._industrial_validate_button)
    snapshot_button = _remember_industrial_button(self, secondary_button("创建数据快照", width=104, parent=data_card))
    snapshot_button.clicked.connect(self._industrial_snapshot_dataset)
    data_row.addWidget(snapshot_button)
    data_layout.addLayout(data_row)
    layout.addWidget(data_card)

    train_card, train_layout = card_frame(parent=widget, margins=(10, 10, 10, 10))
    train_layout.addWidget(section_title("训练联动", parent=train_card))
    model_row = QHBoxLayout()
    model_row.setSpacing(8)
    model_row.addWidget(QLabel("模型权重", train_card))
    self._industrial_model_edit = QLineEdit(train_card)
    self._industrial_model_edit.setPlaceholderText("选择初始权重或训练后的 best.pt")
    model_row.addWidget(self._industrial_model_edit, 1)
    model_row.addWidget(
        _build_path_picker(
            self,
            self._industrial_model_edit,
            title="选择模型权重",
            file_filter="模型权重 (*.pt *.pth *.onnx *.engine);;所有文件 (*)",
        )
    )
    self._industrial_send_train_button = _remember_industrial_button(
        self,
        primary_button("发送到训练页", width=112, parent=train_card),
    )
    self._industrial_send_train_button.clicked.connect(self._industrial_send_to_train_page)
    model_row.addWidget(self._industrial_send_train_button)
    train_layout.addLayout(model_row)
    layout.addWidget(train_card)

    eval_card, eval_layout = card_frame(parent=widget, margins=(10, 10, 10, 10))
    eval_layout.addWidget(section_title("评估与汇总", parent=eval_card))
    eval_row = QHBoxLayout()
    eval_row.setSpacing(8)
    eval_row.addWidget(QLabel("评估 run", eval_card))
    self._industrial_run_edit = QLineEdit(eval_card)
    self._industrial_run_edit.setPlaceholderText("baseline_yolov8n")
    eval_row.addWidget(self._industrial_run_edit, 1)
    self._industrial_eval_button = _remember_industrial_button(
        self,
        primary_button("执行评估", width=92, parent=eval_card),
    )
    self._industrial_eval_button.clicked.connect(self._industrial_eval_run)
    eval_row.addWidget(self._industrial_eval_button)
    eval_layout.addLayout(eval_row)

    pred_row = QHBoxLayout()
    pred_row.setSpacing(8)
    pred_row.addWidget(QLabel("预测标签目录", eval_card))
    self._industrial_pred_labels_edit = QLineEdit(eval_card)
    self._industrial_pred_labels_edit.setPlaceholderText("runs/predict/<run>_test/labels，可留空仅记录模型评估指标")
    pred_row.addWidget(self._industrial_pred_labels_edit, 1)
    pred_row.addWidget(_build_dir_picker(self, self._industrial_pred_labels_edit, title="选择预测标签目录"))
    eval_layout.addLayout(pred_row)

    summary_row = QHBoxLayout()
    summary_row.setSpacing(8)
    summary_row.addWidget(QLabel("汇总 runs", eval_card))
    self._industrial_summary_runs_edit = QLineEdit(eval_card)
    self._industrial_summary_runs_edit.setPlaceholderText("baseline_yolov8n complex_yolov8n improved_aug_yolov8n")
    summary_row.addWidget(self._industrial_summary_runs_edit, 2)
    summary_row.addWidget(QLabel("stem", eval_card))
    self._industrial_summary_stem_edit = QLineEdit(eval_card)
    self._industrial_summary_stem_edit.setPlaceholderText("留空使用服务默认值")
    summary_row.addWidget(self._industrial_summary_stem_edit, 1)
    self._industrial_summarize_button = _remember_industrial_button(
        self,
        primary_button("汇总实验", width=92, parent=eval_card),
    )
    self._industrial_summarize_button.clicked.connect(self._industrial_summarize_runs)
    summary_row.addWidget(self._industrial_summarize_button)
    eval_layout.addLayout(summary_row)
    layout.addWidget(eval_card)

    report_card, report_layout = card_frame(parent=widget, margins=(10, 10, 10, 10))
    report_header = QHBoxLayout()
    report_header.addWidget(section_title("报告预览", parent=report_card))
    report_header.addStretch()
    refresh_report_button = _remember_industrial_button(self, secondary_button("刷新报告", width=88, parent=report_card))
    refresh_report_button.clicked.connect(self._industrial_refresh_report_preview)
    report_header.addWidget(refresh_report_button)
    report_layout.addLayout(report_header)
    self._industrial_report_status = muted_label("", parent=report_card)
    report_layout.addWidget(self._industrial_report_status)
    self._industrial_report_table = create_data_table(
        ["Run", "Precision", "Recall", "mAP50", "mAP50-95", "FP", "FN", "FPS"],
        stretch_column=0,
        accessible_name="工业缺陷实验汇总表",
        parent=report_card,
    )
    self._industrial_report_table.setMinimumHeight(130)
    report_layout.addWidget(self._industrial_report_table)
    layout.addWidget(report_card)

    self._industrial_exp_status = muted_label("", parent=widget)
    layout.addWidget(self._industrial_exp_status)
    self._industrial_exp_log = create_log_text_edit(parent=widget)
    self._industrial_exp_log.setMinimumHeight(160)
    layout.addWidget(self._industrial_exp_log, 1)

    self._industrial_refresh_status()
    self._industrial_refresh_report_preview()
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

    def _action() -> Any:
        return _industrial_service().init_dataset(dataset_name)

    def _on_success(result: Any) -> None:
        data_yaml = _result_value(result, "data_yaml", "")
        if data_yaml:
            self._industrial_data_edit.setText(str(data_yaml))

    _start_industrial_action(self, "初始化数据集", _action, on_success=_on_success)


def _industrial_import_mvtec_dataset(self) -> None:
    dataset_name = self._industrial_dataset_name_edit.text().strip()
    source_root = self._industrial_source_root_edit.text().strip() or None

    def _action() -> Any:
        return _industrial_service().import_mvtec_dataset(dataset_name=dataset_name, source_root=source_root)

    def _on_success(result: Any) -> None:
        data_yaml = _result_value(result, "data_yaml", "")
        if data_yaml:
            self._industrial_data_edit.setText(str(data_yaml))

    _start_industrial_action(self, "导入 MVTec Smoke 数据", _action, on_success=_on_success)


def _industrial_validate_dataset(self) -> None:
    data_config = self._industrial_data_edit.text().strip()

    def _action() -> Any:
        return _industrial_service().validate_dataset(data_config).to_dict()

    _start_industrial_action(self, "校验数据集", _action)


def _industrial_snapshot_dataset(self) -> None:
    data_config = self._industrial_data_edit.text().strip()

    def _action() -> Any:
        return _industrial_service().snapshot_dataset(data_config)

    _start_industrial_action(self, "创建数据快照", _action)


def _industrial_eval_run(self) -> None:
    run_name = self._industrial_run_edit.text().strip()
    model_path = self._industrial_model_edit.text().strip()
    data_config = self._industrial_data_edit.text().strip()
    pred_labels = self._industrial_pred_labels_edit.text().strip() or None

    def _action() -> Any:
        record = _industrial_service().evaluate_run(
            run_name=run_name,
            model_path=model_path,
            data_config=data_config,
            prediction_labels_dir=pred_labels,
        )
        return record.to_dict()

    _start_industrial_action(self, "执行评估", _action)


def _industrial_summarize_runs(self) -> None:
    run_names = [
        item
        for item in re.split(r"[\s,;]+", self._industrial_summary_runs_edit.text().strip())
        if item
    ]
    stem = self._industrial_summary_stem_edit.text().strip()

    def _action() -> Any:
        service = _industrial_service()
        if stem:
            return service.summarize_runs(run_names, stem)
        return service.summarize_runs(run_names)

    def _on_success(result: Any) -> None:
        csv_path = _result_value(result, "csv_path", "")
        self._industrial_refresh_report_preview(str(csv_path) if csv_path else None)

    _start_industrial_action(self, "汇总实验", _action, on_success=_on_success)


def _industrial_send_to_train_page(self) -> None:
    data_config = self._industrial_data_edit.text().strip()
    model_path = self._industrial_model_edit.text().strip()
    if not data_config:
        _show_industrial_toast("请先选择工业实验 data.yaml。", "WARN")
        return

    try:
        for widget in QApplication.topLevelWidgets():
            if not hasattr(widget, "_layout_manager"):
                continue
            layout_manager = widget._layout_manager
            train_page = layout_manager._get_page("train")
            if train_page is None or not hasattr(train_page, "_data_yaml_path"):
                continue

            train_page._data_yaml_path = data_config
            if hasattr(train_page, "_dataset_lbl"):
                train_page._dataset_lbl.setText(Path(data_config).name)
                train_page._dataset_lbl.setToolTip(data_config)
            if model_path and hasattr(train_page, "_model_pt_path"):
                train_page._model_pt_path = model_path
                if hasattr(train_page, "_model_lbl"):
                    train_page._model_lbl.setText(Path(model_path).name)
                    train_page._model_lbl.setToolTip(model_path)
                if hasattr(train_page, "_refresh_model_capability_state"):
                    train_page._refresh_model_capability_state()

            layout_manager.switch_page("train")
            if hasattr(widget, "nav_bar"):
                widget.nav_bar.set_page("train")
            _show_industrial_toast("已切换到训练页，并填入工业实验数据集。", "OK")
            return
    except Exception as exc:
        _append_industrial_log(self, f"发送到训练页失败：{exc}")

    _show_industrial_toast(f"训练页未就绪，data.yaml：{data_config}", "INFO")


def _industrial_report_candidates(self, preferred_csv: str | None = None) -> list[Path]:
    candidates: list[Path] = []
    if preferred_csv:
        preferred = Path(preferred_csv)
        if preferred.is_file():
            candidates.append(preferred)

    stem = ""
    if hasattr(self, "_industrial_summary_stem_edit"):
        stem = self._industrial_summary_stem_edit.text().strip()
    for directory in _configured_report_dirs():
        if stem:
            exact = directory / f"{stem}.csv"
            if exact.is_file():
                candidates.append(exact)
        if directory.is_dir():
            candidates.extend(directory.glob("*.csv"))

    unique: dict[str, Path] = {}
    for path in candidates:
        unique[str(path.resolve())] = path
    return sorted(unique.values(), key=lambda path: path.stat().st_mtime, reverse=True)


def _industrial_refresh_report_preview(self, preferred_csv: str | None = None) -> None:
    table = getattr(self, "_industrial_report_table", None)
    status = getattr(self, "_industrial_report_status", None)
    if table is None:
        return

    table.setRowCount(0)
    candidates = _industrial_report_candidates(self, preferred_csv)
    if not candidates:
        if status is not None:
            status.setText("尚未发现实验汇总 CSV。")
        set_table_empty_state(table, True, title="暂无实验汇总", message="完成汇总实验后会在这里显示核心指标。")
        return

    csv_path = candidates[0]
    rows: list[dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = [dict(row) for row in reader]

    columns = [
        "run_name",
        "Precision",
        "Recall",
        "mAP50",
        "mAP50-95",
        "false_positive",
        "false_negative",
        "fps",
    ]
    table.setRowCount(len(rows))
    for row_index, row in enumerate(rows):
        for col_index, key in enumerate(columns):
            table.setItem(row_index, col_index, QTableWidgetItem(str(row.get(key, ""))))
    if status is not None:
        status.setText(f"当前预览：{csv_path}")
    set_table_empty_state(table, not rows, title="汇总为空", message=str(csv_path))


def _industrial_open_reports(self) -> None:
    reports_dir = _industrial_service().settings.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)
    if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(reports_dir).resolve()))):
        _show_industrial_toast(f"报告目录：{reports_dir}", "INFO")


def install_dataset_page_industrial_experiment_tab(dataset_page_cls) -> None:
    """Attach the industrial experiment tab to DatasetPage."""
    for func in (
        _build_industrial_experiment_tab,
        _industrial_refresh_status,
        _industrial_init_dataset,
        _industrial_import_mvtec_dataset,
        _industrial_validate_dataset,
        _industrial_snapshot_dataset,
        _industrial_eval_run,
        _industrial_summarize_runs,
        _industrial_send_to_train_page,
        _industrial_refresh_report_preview,
        _industrial_open_reports,
    ):
        setattr(dataset_page_cls, func.__name__, func)


__all__ = ["install_dataset_page_industrial_experiment_tab"]
