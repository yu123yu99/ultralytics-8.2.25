#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Advanced and platform tab builders extracted from DatasetPage."""

from __future__ import annotations

import importlib
import logging

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QLabel,
    QPushButton,
    QHBoxLayout,
    QVBoxLayout,
    QWidget,
)

from yolov8.gui.widgets.gui_defaults import get_gui_int_default
from yolov8.gui.widgets.toast_notification import ToastNotification


logger = logging.getLogger(__name__)


def _dataset_advanced_default_int(key: str) -> int:
    return get_gui_int_default(f"dataset_page_advanced.{key}")


def _dataset_advanced_preview(text: object, max_chars_key: str) -> str:
    value = str(text)
    max_chars = max(1, _dataset_advanced_default_int(max_chars_key))
    if len(value) <= max_chars:
        return value
    return f"{value[:max_chars]}..."


def _dataset_advanced_duration_name(level: str) -> str:
    return {
        "OK": "success",
        "ERROR": "error",
        "WARN": "warning",
        "INFO": "info",
    }.get(str(level).upper(), "info")


def _show_dataset_advanced_toast(
    message: str, level: str, duration_name: str | None = None
) -> None:
    ToastNotification.show_message(
        message,
        level=level,
        duration_ms=_dataset_advanced_default_int(
            f"toast_{duration_name or _dataset_advanced_duration_name(level)}_duration_ms"
        ),
    )


def _build_advanced_analytics_tab(self) -> QWidget:
    """Build the advanced analytics landing tab."""
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setSpacing(12)
    layout.setContentsMargins(12, 12, 12, 12)

    title = QLabel("🔬 高级数据集分析工具集")
    title.setObjectName("PageTitle")
    layout.addWidget(title)

    desc_lines = [
        ("🌐 语义嵌入可视化", "提取图像特征，用 UMAP/t-SNE 展示样本分布，帮助发现离群样本。"),
        ("🧹 语义去重", "结合 pHash 与相似度分析，识别并清理重复或冗余图像。"),
        ("🛰 主动学习采样", "从未标注样本中挑出最有代表性或最有信息量的图片。"),
        ("🗺️ 标注热力图", "分析标注框空间分布，识别中心偏置、尺度偏置等问题。"),
        ("🔬 高级任务校验", "针对分割与关键点任务做更深入的标注格式检查和修复。"),
    ]

    for icon_title, feat_desc in desc_lines:
        row = QHBoxLayout()
        lbl_title = QLabel(icon_title)
        lbl_title.setObjectName("SectionTitle")
        lbl_title.setFixedWidth(200)
        lbl_desc = QLabel(feat_desc)
        lbl_desc.setObjectName("MutedText")
        lbl_desc.setWordWrap(True)
        row.addWidget(lbl_title)
        row.addWidget(lbl_desc, 1)
        layout.addLayout(row)

    layout.addStretch()

    btn_open = QPushButton("🪄 打开高级分析工具集")
    btn_open.setObjectName("BtnPrimary")
    btn_open.setFixedWidth(220)
    btn_open.setFixedHeight(38)
    btn_open.setCursor(Qt.CursorShape.PointingHandCursor)
    layout.addWidget(btn_open)

    def _open_dialog() -> None:
        try:
            from yolov8.gui.dialogs.advanced_dataset_dialog import AdvancedDatasetDialog

            dialog = AdvancedDatasetDialog(parent=self)
            dialog.exec()
        except Exception as exc:
            logger.exception("打开高级分析工具失败: %s", exc)
            _show_dataset_advanced_toast(
                f"启动失败: {_dataset_advanced_preview(exc, 'toast_error_message_max_chars')}",
                "ERROR",
            )

    btn_open.clicked.connect(_open_dialog)
    return widget


def _build_pseudo_label_tab(self) -> QWidget:
    """Build the pseudo-label engine tab."""
    widget = QWidget()
    layout = QVBoxLayout(widget)

    title = QLabel("🏷️ 半监督大批量伪标签生成器")
    title.setObjectName("PageTitle")
    layout.addWidget(title)

    desc = QLabel(
        "利用教师模型为未标注图像自动生成高质量伪标签，"
        "并可直接输出标准 YOLO 训练文本。"
    )
    desc.setObjectName("MutedText")
    desc.setWordWrap(True)
    layout.addWidget(desc)

    layout.addStretch()

    btn = QPushButton("🪄 启动伪标签引擎")
    btn.setObjectName("BtnPrimary")
    btn.setFixedHeight(40)

    def _open_dialog() -> None:
        try:
            from yolov8.gui.dialogs.pseudo_label_dialog import PseudoLabelDialog

            dialog = PseudoLabelDialog(parent=self)
            dialog.exec()
        except Exception as exc:
            logger.exception("启动伪标签引擎失败: %s", exc)
            _show_dataset_advanced_toast(
                f"启动失败: {_dataset_advanced_preview(exc, 'toast_error_message_max_chars')}",
                "ERROR",
            )

    btn.clicked.connect(_open_dialog)
    layout.addWidget(btn)
    return widget


def _build_simple_tab(
    self,
    icon_title: str,
    desc_text: str,
    btn_text: str,
    dialog_module: str,
    dialog_class: str,
) -> QWidget:
    """Shared builder for lightweight landing tabs."""
    widget = QWidget()
    layout = QVBoxLayout(widget)

    title = QLabel(icon_title)
    title.setObjectName("PageTitle")
    layout.addWidget(title)

    desc = QLabel(desc_text)
    desc.setObjectName("MutedText")
    desc.setWordWrap(True)
    layout.addWidget(desc)

    layout.addStretch()

    btn = QPushButton(btn_text)
    btn.setObjectName("BtnPrimary")
    btn.setFixedHeight(40)

    def _open_dialog() -> None:
        try:
            module = importlib.import_module(dialog_module)
            dialog_cls = getattr(module, dialog_class)
            dialog = dialog_cls(parent=self)
            dialog.exec()
        except Exception as exc:
            _show_dataset_advanced_toast(
                f"加载插件面板失败: {_dataset_advanced_preview(exc, 'toast_error_message_max_chars')}",
                "ERROR",
            )

    btn.clicked.connect(_open_dialog)
    layout.addWidget(btn)
    return widget


def _build_drift_tracker_tab(self) -> QWidget:
    return _build_simple_tab(
        self,
        "📉 数据集分布一致性与漂移感知引擎",
        "利用 KL 散度测量生产集与训练集的色彩、亮度、宽高比等分布差异，"
        "提前预警模型退化与数据漂移。",
        "⚖️ 打开数据分布漂移追踪器",
        "yolov8.gui.dialogs.drift_tracker_dialog",
        "DriftTrackerDialog",
    )


def _build_version_ingest_tab(self) -> QWidget:
    return _build_simple_tab(
        self,
        "🐙 多格式接管与版本快照池",
        "提供 VOC XML / COCO JSON 到 YOLO 的无感转换，同时支持只读快照与回滚。",
        "💿 打开异构接管与数据时空机",
        "yolov8.gui.dialogs.dataset_version_dialog",
        "DataIngestVersionDialog",
    )


def _build_label_cleaner_tab(self) -> QWidget:
    return _build_simple_tab(
        self,
        "🧹 弱监督智能洗标与排雷器",
        "结合教师模型与现有 Ground Truth，识别漏标、错位和分类错误等污染数据。",
        "🔎 召唤智能查错质检导师",
        "yolov8.gui.dialogs.label_cleaner_dialog",
        "LabelCleanerDialog",
    )


def _build_remote_sync_tab(self) -> QWidget:
    return _build_simple_tab(
        self,
        "🌐 远程集群挂载与 SSH 隧道同步",
        "通过安全的 SSH/SFTP 通道按需拉取脱敏后的数据切片，支持本地蒸馏训练。",
        "🔗 建立集群时空隧道",
        "yolov8.gui.dialogs.remote_sync_dialog",
        "RemoteSyncDialog",
    )


def install_dataset_page_advanced_tabs(dataset_page_cls) -> None:
    """Attach extracted advanced/platform tabs to DatasetPage."""
    for fn in [
        _build_advanced_analytics_tab,
        _build_pseudo_label_tab,
        _build_simple_tab,
        _build_drift_tracker_tab,
        _build_version_ingest_tab,
        _build_label_cleaner_tab,
        _build_remote_sync_tab,
    ]:
        setattr(dataset_page_cls, fn.__name__, fn)


__all__ = ["install_dataset_page_advanced_tabs"]
