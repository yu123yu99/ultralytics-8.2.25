#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型信息卡 (ModelInfoCard)

显示当前加载模型的元信息：名称、类别数、文件大小、设备等。
被动接受 stats_updated 信号字典中的 model_names 字段来实时刷新类别列表摘要。
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore    import Qt
from PySide6.QtWidgets import (
    QFrame, QVBoxLayout, QHBoxLayout,
    QLabel, QSpacerItem, QSizePolicy
)

from yolov8.config.config_utils import GUIConfigManager


class ModelInfoCard(QFrame):
    """
    模型信息展示卡片。

    在主控台页面右下角展示当前模型的静态和动态属性。
    """

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self._config   = GUIConfigManager()
        self._build_ui()
        self._load_static_info()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(6)

        title_row = QHBoxLayout()
        title = QLabel("模型信息")
        title.setObjectName("CardTitle")
        title_row.addWidget(title)
        title_row.addStretch()

        self._status_chip = QLabel("待检查")
        self._status_chip.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._status_chip.setStyleSheet(
            self._chip_style("#22D3EE", "rgba(8, 145, 178, 0.14)")
        )
        title_row.addWidget(self._status_chip)
        root.addLayout(title_row)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet("color: #1F2937;")
        root.addWidget(sep)

        # 静态信息
        self._rows: dict[str, QLabel] = {}
        fields = [
            ("model_name",  "模型文件"),
            ("file_size",   "文件大小"),
            ("device",      "推理设备"),
            ("class_count", "类别数量"),
        ]
        for key, label in fields:
            row = QHBoxLayout()
            lbl_key = QLabel(f"{label}:")
            lbl_key.setStyleSheet("color: #6B7280; font-size: 11px;")
            lbl_key.setFixedWidth(65)
            val = QLabel("—")
            val.setStyleSheet("color: #D1D5DB; font-size: 11px;")
            val.setWordWrap(True)
            row.addWidget(lbl_key)
            row.addWidget(val, 1)
            root.addLayout(row)
            self._rows[key] = val
        self._rows["class_count"].setText("待推理")

        # 动态类别列表（首行 5 个）
        root.addSpacerItem(
            QSpacerItem(
                0,
                0,
                QSizePolicy.Policy.Minimum,
                QSizePolicy.Policy.Expanding,
            )
        )

        self._classes_panel = QFrame()
        self._classes_panel.setObjectName("ModelClassesPanel")
        self._classes_panel.setStyleSheet(
            """
            QFrame#ModelClassesPanel {
                background: rgba(15, 23, 42, 0.52);
                border: 1px solid rgba(75, 85, 99, 0.48);
                border-radius: 8px;
            }
            """
        )
        classes_layout = QVBoxLayout(self._classes_panel)
        classes_layout.setContentsMargins(10, 9, 10, 9)
        classes_layout.setSpacing(4)

        self._classes_title = QLabel("类别摘要")
        self._classes_title.setStyleSheet(
            "color: #CBD5E1; font-size: 11px; font-weight: 700; "
            "background: transparent; border: none;"
        )

        self._classes_label = QLabel("推理开始后显示模型类别摘要")
        self._classes_label.setStyleSheet(
            "color: #64748B; font-size: 10px; "
            "background: transparent; border: none;"
        )
        self._classes_label.setWordWrap(True)
        classes_layout.addWidget(self._classes_title)
        classes_layout.addWidget(self._classes_label)
        root.addWidget(self._classes_panel)

    @staticmethod
    def _chip_style(color: str, background: str) -> str:
        return (
            f"color: {color}; background: {background};"
            "border: 1px solid rgba(148, 163, 184, 0.22);"
            "border-radius: 8px; font-size: 10px; font-weight: 800;"
            "padding: 3px 8px;"
        )

    def _set_status(self, text: str, color: str, background: str) -> None:
        self._status_chip.setText(text)
        self._status_chip.setStyleSheet(self._chip_style(color, background))

    def _load_static_info(self) -> None:
        """从 config.yaml 读取模型路径并展示文件大小。"""
        from yolov8.utils.common.path import get_path_helper

        prediction = self._config.get_prediction_params()
        model_rel: str = self._config.get_model_path("yolov8/weights/yolov8n.pt")
        device: str = str(prediction["device"])

        self._rows["model_name"].setText(Path(model_rel).name)
        self._rows["device"].setText(device)

        try:
            model_abs = get_path_helper()._resolve_path(model_rel, create=False)
            # 兼容旧配置里的 "weights/xxx.pt" 写法。
            if not model_abs.exists() and str(model_rel).startswith("weights/"):
                model_abs = get_path_helper()._resolve_path(
                    f"yolov8/{model_rel}",
                    create=False,
                )

            if model_abs.exists():
                size_mb = model_abs.stat().st_size / 1024 / 1024
                self._rows["file_size"].setText(f"{size_mb:.1f} MB")
                self._set_status(
                    "模型可用",
                    "#39FF14",
                    "rgba(20, 83, 45, 0.28)",
                )
            else:
                self._rows["file_size"].setText("未找到")
                self._set_status(
                    "模型缺失",
                    "#F59E0B",
                    "rgba(120, 53, 15, 0.30)",
                )
        except Exception:
            self._rows["file_size"].setText("—")
            self._set_status("待检查", "#22D3EE", "rgba(8, 145, 178, 0.14)")

    # ------------------------------------------------------------------
    # 公有 API
    # ------------------------------------------------------------------

    def update_from_stats(self, stats: dict) -> None:
        """
        接收 VideoThread.stats_updated 信号，更新类别元信息。

        Args:
            stats: 包含 model_names {int: str} 的推理统计字典。
        """
        model_names: dict[int, str] = stats.get("model_names", {})
        if not model_names:
            return

        count = len(model_names)
        if self._rows["class_count"].text() == str(count):
            return  # 未变化则跳过

        self._rows["class_count"].setText(str(count))
        # 显示前 10 个类别（中文/原文）
        preview = ", ".join(v for v in list(model_names.values())[:10])
        if count > 10:
            preview += f" ... 共 {count} 类"
        self._classes_label.setText(preview)
        self._set_status("类别就绪", "#39FF14", "rgba(20, 83, 45, 0.28)")
