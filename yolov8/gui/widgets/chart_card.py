#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
训练曲线折线图卡 (ChartCard)

使用 pyqtgraph 绘制训练过程中的 Loss / Accuracy 双曲线，支持实时追加数据点。
若 pyqtgraph 未安装，则显示降级占位提示。
"""
from __future__ import annotations

import logging
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QStackedWidget,
    QVBoxLayout,
)

logger = logging.getLogger(__name__)

from yolov8.config.config_utils import GUIConfigManager

try:
    import pyqtgraph as pg
    _PG_AVAILABLE = True
except ImportError:
    _PG_AVAILABLE = False
    logger.warning("ChartCard: pyqtgraph 未安装，折线图功能降级为占位提示。")


class ChartCard(QFrame):
    """
    训练曲线折线图卡。

    外部按 epoch 调用 append_point(train_loss, val_loss) 追加数据。
    """

    def __init__(
        self,
        title: str = "训练进度",
        parent=None,
        *,
        config: Any | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self.setMinimumHeight(200)
        self._train_data: list[float] = []
        self._val_data:   list[float] = []
        self._config = config or GUIConfigManager()
        self._chart_palette = self._load_chart_palette()
        self._build_ui(title)

    def _load_chart_palette(self) -> dict[str, str]:
        theme = "light" if self._config.get_theme() == "light" else "dark"
        palette: dict[str, str] = {}
        for key in (
            "train_loss_color",
            "val_loss_color",
            "plot_bg_color",
            "text_color",
        ):
            config_key = f"gui.chart.{theme}.{key}"
            value = self._config.get(config_key, None)
            if value in (None, ""):
                raise KeyError(f"缺少图表主题配置: {config_key}")
            palette[key] = str(value)
        return palette

    def _build_ui(self, title: str) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 12)
        root.setSpacing(8)

        # 卡片标题行
        title_row = QHBoxLayout()
        title_lbl = QLabel(title)
        title_lbl.setObjectName("CardTitle")
        title_row.addWidget(title_lbl)
        title_row.addStretch()

        train_color = self._chart_palette["train_loss_color"]
        val_color = self._chart_palette["val_loss_color"]
        bg_color = self._chart_palette["plot_bg_color"]
        foreground_color = self._chart_palette["text_color"]

        # 图例
        if _PG_AVAILABLE:
            for is_train, text in [(True, "训练损失"), (False, "验证损失")]:
                dot = QLabel("●")
                dot.setObjectName("ChartLegendDot")
                dot.setProperty("type", "train" if is_train else "val")
                lbl = QLabel(text)
                lbl.setObjectName("ChartLegendLabel")
                title_row.addWidget(dot)
                title_row.addWidget(lbl)

        self._status_chip = QLabel("待训练")
        self._status_chip.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._status_chip.setObjectName("ChartStateChip")
        self._status_chip.setProperty("status", "idle")
        title_row.addWidget(self._status_chip)
        root.addLayout(title_row)

        if _PG_AVAILABLE:
            pg.setConfigOption("antialias",  True)

            self._plot_widget = pg.PlotWidget()
            self._plot_widget.setBackground(bg_color)
            self._plot_widget.setMinimumHeight(160)
            self._plot_widget.showGrid(x=True, y=True, alpha=0.15)
            for axis_name, label in (("bottom", "课次"), ("left", "损失值")):
                axis = self._plot_widget.getAxis(axis_name)
                axis.setLabel(label, color=foreground_color)
                axis.setPen(pg.mkPen(foreground_color))
                axis.setTextPen(pg.mkPen(foreground_color))

            self._curve_train = self._plot_widget.plot(
                pen=pg.mkPen(color=train_color, width=2), name="训练损失"
            )
            self._curve_val = self._plot_widget.plot(
                pen=pg.mkPen(
                    color=val_color,
                    width=2,
                    style=pg.QtCore.Qt.PenStyle.DashLine,
                ),
                name="验证损失",
            )
            self._empty_panel = self._make_empty_panel()
            self._chart_stack = QStackedWidget()
            self._chart_stack.addWidget(self._empty_panel)
            self._chart_stack.addWidget(self._plot_widget)
            self._chart_stack.setCurrentWidget(self._empty_panel)
            root.addWidget(self._chart_stack, 1)
        else:
            self._set_status("缺少依赖", "warn")
            self._empty_panel = self._make_empty_panel(
                title="曲线组件不可用",
                hint="安装 pyqtgraph 后可显示训练/验证损失曲线",
            )
            root.addWidget(self._empty_panel, 1)

    def _set_status(self, text: str, status: str) -> None:
        self._status_chip.setText(text)
        self._status_chip.setProperty("status", status)
        self._status_chip.style().unpolish(self._status_chip)
        self._status_chip.style().polish(self._status_chip)

    @staticmethod
    def _make_empty_panel(
        title: str = "等待训练数据",
        hint: str = "训练开始后将显示训练/验证损失曲线",
    ) -> QFrame:
        panel = QFrame()
        panel.setObjectName("ChartEmptyPanel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(14, 16, 14, 16)
        layout.setSpacing(5)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        title_label = QLabel(title)
        title_label.setObjectName("ChartEmptyTitle")
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        hint_label = QLabel(hint)
        hint_label.setObjectName("ChartEmptyHint")
        hint_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint_label.setWordWrap(True)

        layout.addWidget(title_label)
        layout.addWidget(hint_label)
        return panel

    # ------------------------------------------------------------------
    # 公有 API
    # ------------------------------------------------------------------

    def append_point(self, train_loss: float, val_loss: float) -> None:
        """追加一个 epoch 的数据点并刷新图表。"""
        if not _PG_AVAILABLE:
            return
        self._train_data.append(train_loss)
        self._val_data.append(val_loss)
        x = list(range(len(self._train_data)))
        self._curve_train.setData(x, self._train_data)
        self._curve_val.setData(x, self._val_data)
        self._chart_stack.setCurrentWidget(self._plot_widget)
        self._set_status("训练中", "running")

    def reset(self) -> None:
        """清空所有数据点。"""
        self._train_data.clear()
        self._val_data.clear()
        if _PG_AVAILABLE:
            self._curve_train.setData([], [])
            self._curve_val.setData([], [])
            self._chart_stack.setCurrentWidget(self._empty_panel)
            self._set_status("待训练", "idle")
