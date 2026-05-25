#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CalibrationPage 的页面布局。"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from yolov8.gui.widgets.gui_defaults import get_gui_float_default, get_gui_int_default

_BG = "#0D1117"
_SURFACE = "#161B22"
_BORDER = "#30363D"
_CYAN = "#58A6FF"
_GREEN = "#3FB950"
_YELLOW = "#D29922"
_RED = "#F85149"
_TEXT = "#E6EDF3"
_TEXT_DIM = "#8B949E"
_CARD = "#1C2128"


def _setup_ui(self) -> None:
    self.setStyleSheet(f"background: {_BG}; color: {_TEXT};")
    root = QVBoxLayout(self)
    root.setContentsMargins(16, 16, 16, 16)
    root.setSpacing(12)

    title_row = QHBoxLayout()
    icon = QLabel("标")
    icon.setStyleSheet("font-size: 22px; background: transparent;")
    title = QLabel("摄像头标定")
    title.setStyleSheet(
        f"color: {_TEXT}; font-size: 18px; font-weight: 700; background: transparent;"
    )
    sub = QLabel("棋盘格采集、标定求解与参数导出")
    sub.setStyleSheet(
        f"color: {_TEXT_DIM}; font-size: 11px; background: transparent;"
    )
    col = QVBoxLayout()
    col.setSpacing(0)
    col.addWidget(title)
    col.addWidget(sub)
    title_row.addWidget(icon)
    title_row.addSpacing(8)
    title_row.addLayout(col)
    title_row.addStretch()
    root.addLayout(title_row)

    splitter = QSplitter(Qt.Orientation.Horizontal)

    left = QFrame()
    left.setStyleSheet(
        f"background: {_SURFACE}; border: 1px solid {_BORDER}; border-radius: 10px;"
    )
    left_layout = QVBoxLayout(left)
    left_layout.setContentsMargins(4, 4, 4, 4)
    self._preview_lbl = QLabel("点击“开始预览”以打开摄像头")
    self._preview_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
    self._preview_lbl.setStyleSheet(
        f"color: {_TEXT_DIM}; font-size: 14px; background: transparent;"
    )
    self._preview_lbl.setSizePolicy(
        QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
    )
    left_layout.addWidget(self._preview_lbl)

    self._progress_bar = QProgressBar()
    self._progress_bar.setRange(0, self._target_frames)
    self._progress_bar.setValue(0)
    self._progress_bar.setStyleSheet(
        f"""
            QProgressBar {{
                background: {_CARD}; border: 1px solid {_BORDER};
                border-radius: 4px; color: {_TEXT}; font-size: 11px; text-align: center;
            }}
            QProgressBar::chunk {{ background: {_CYAN}; border-radius: 3px; }}
        """
    )
    left_layout.addWidget(self._progress_bar)

    self._progress_lbl = QLabel("已采集 0 / 20 张有效标定图像")
    self._progress_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
    self._progress_lbl.setStyleSheet(
        f"color: {_TEXT_DIM}; font-size: 11px; background: transparent;"
    )
    left_layout.addWidget(self._progress_lbl)
    splitter.addWidget(left)

    right = QWidget()
    right.setStyleSheet("background: transparent;")
    right_layout = QVBoxLayout(right)
    right_layout.setContentsMargins(8, 0, 0, 0)
    right_layout.setSpacing(10)

    param_grp = QGroupBox("标定板参数")
    param_grp.setStyleSheet(self._grp_style())
    pg = QGridLayout(param_grp)
    pg.setSpacing(8)

    pg.addWidget(QLabel("摄像头索引:"), 0, 0)
    self._cam_idx = QSpinBox()
    self._cam_idx.setRange(0, 8)
    self._cam_idx.setValue(get_gui_int_default("calibration.camera_index"))
    self._cam_idx.setStyleSheet(self._input_style())
    pg.addWidget(self._cam_idx, 0, 1)

    pg.addWidget(QLabel("棋盘宽度（内角点）:"), 1, 0)
    self._board_w_sb = QSpinBox()
    self._board_w_sb.setRange(3, 20)
    self._board_w_sb.setValue(get_gui_int_default("calibration.board_width"))
    self._board_w_sb.setStyleSheet(self._input_style())
    pg.addWidget(self._board_w_sb, 1, 1)

    pg.addWidget(QLabel("棋盘高度（内角点）:"), 2, 0)
    self._board_h_sb = QSpinBox()
    self._board_h_sb.setRange(3, 20)
    self._board_h_sb.setValue(get_gui_int_default("calibration.board_height"))
    self._board_h_sb.setStyleSheet(self._input_style())
    pg.addWidget(self._board_h_sb, 2, 1)

    pg.addWidget(QLabel("方格边长 (mm):"), 3, 0)
    self._sq_size_sb = QDoubleSpinBox()
    self._sq_size_sb.setRange(1.0, 200.0)
    self._sq_size_sb.setValue(get_gui_float_default("calibration.square_size_mm"))
    self._sq_size_sb.setStyleSheet(self._input_style())
    pg.addWidget(self._sq_size_sb, 3, 1)

    pg.addWidget(QLabel("目标采集帧数:"), 4, 0)
    self._target_sb = QSpinBox()
    self._target_sb.setRange(5, 100)
    self._target_sb.setValue(get_gui_int_default("calibration.target_frames"))
    self._target_sb.setStyleSheet(self._input_style())
    pg.addWidget(self._target_sb, 4, 1)

    right_layout.addWidget(param_grp)

    btn_layout = QHBoxLayout()
    self._btn_start = QPushButton("开始预览")
    self._btn_start.setStyleSheet(self._btn_style(_CYAN))
    self._btn_start.clicked.connect(self._on_start)
    btn_layout.addWidget(self._btn_start)

    self._btn_stop = QPushButton("停止")
    self._btn_stop.setStyleSheet(self._btn_style(_RED))
    self._btn_stop.setEnabled(False)
    self._btn_stop.clicked.connect(self._on_stop)
    btn_layout.addWidget(self._btn_stop)

    self._btn_calib = QPushButton("开始标定")
    self._btn_calib.setStyleSheet(self._btn_style(_YELLOW))
    self._btn_calib.setEnabled(False)
    self._btn_calib.clicked.connect(self._on_calibrate)
    btn_layout.addWidget(self._btn_calib)
    right_layout.addLayout(btn_layout)

    self._btn_save = QPushButton("保存内参到 config.yaml")
    self._btn_save.setStyleSheet(self._btn_style(_GREEN))
    self._btn_save.setEnabled(False)
    self._btn_save.clicked.connect(self._on_save)
    right_layout.addWidget(self._btn_save)

    self._btn_reset = QPushButton("重置")
    self._btn_reset.setStyleSheet(self._btn_style(_TEXT_DIM))
    self._btn_reset.clicked.connect(self._on_reset)
    right_layout.addWidget(self._btn_reset)

    result_grp = QGroupBox("标定结果")
    result_grp.setStyleSheet(self._grp_style())
    result_layout = QVBoxLayout(result_grp)
    self._result_text = QTextEdit()
    self._result_text.setReadOnly(True)
    self._result_text.setMinimumHeight(180)
    self._result_text.setStyleSheet(
        f"""
            background: {_CARD}; color: {_CYAN}; border: 1px solid {_BORDER};
                border-radius: 6px; font-family: 'Cascadia Code', 'Consolas', 'Courier New'; font-size: 11px;
        """
    )
    self._result_text.setPlaceholderText("标定结果会显示在这里")
    result_layout.addWidget(self._result_text)
    right_layout.addWidget(result_grp)

    right_layout.addStretch()
    splitter.addWidget(right)
    splitter.setSizes([600, 360])
    root.addWidget(splitter, 1)

    self._status_lbl = QLabel("就绪：请先配置标定板参数并开始预览")
    self._status_lbl.setStyleSheet(
        f"color: {_TEXT_DIM}; font-size: 11px; background: transparent;"
    )
    root.addWidget(self._status_lbl)


def _grp_style(self) -> str:
    return f"""
        QGroupBox {{
            color: {_CYAN}; font-size: 12px; font-weight: 600;
            border: 1px solid {_BORDER}; border-radius: 8px;
            margin-top: 8px; padding: 10px;
            background: {_CARD};
        }}
        QGroupBox::title {{
            subcontrol-origin: margin; left: 10px;
        }}
        QLabel {{ color: {_TEXT}; font-size: 11px; background: transparent; }}
    """


def _input_style(self) -> str:
    return f"""
        background: {_SURFACE}; color: {_TEXT};
        border: 1px solid {_BORDER}; border-radius: 6px;
        padding: 4px 8px;
    """


def _btn_style(self, color: str) -> str:
    return f"""
        QPushButton {{
            background: {color}22; color: {color};
            border: 1px solid {color}55; border-radius: 6px;
            padding: 7px 14px; font-size: 12px; font-weight: 600;
        }}
        QPushButton:hover {{ background: {color}44; }}
        QPushButton:disabled {{ background: #222; color: #555; border-color: #444; }}
    """


def install_calibration_page_sections(page_cls) -> None:
    page_cls._setup_ui = _setup_ui
    page_cls._grp_style = _grp_style
    page_cls._input_style = _input_style
    page_cls._btn_style = _btn_style


__all__ = [
    "_btn_style",
    "_grp_style",
    "_input_style",
    "_setup_ui",
    "install_calibration_page_sections",
]
