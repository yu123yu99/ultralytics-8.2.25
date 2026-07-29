#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
顶部操作控制栏 (ControlBar)

包含：应用标题、模型选择下拉框、摄像头/文件选择按钮、
      推理启停按钮、置信度快速滑块。
"""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import Qt, Signal, QThread
from PySide6.QtGui import QResizeEvent
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QComboBox,
    QSlider,
    QSizePolicy,
    QSpacerItem,
    QFileDialog,
    QStyle,
    QLayout,
)

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.widgets.control_bar_layout import (
    ControlBarLayoutSettings,
    ControlBarMode,
)
from yolov8.gui.widgets.control_metrics import apply_action_button_metrics
from yolov8.utils.common.env_config import get_config_manager
from yolov8.utils.model_artifacts import (
    resolve_available_model_path,
    to_unified_relative_path,
)


logger = logging.getLogger(__name__)


class _CamScanThread(QThread):
    """
    后台摄像头扫描线程（继承 QThread，直接重写 run()）。
    扫描完成后发射 scan_done 信号，Qt 自动跨线程排队到主线程处理。
    """

    scan_done = Signal(list)  # [(label, cam_id), ...]

    def __init__(self, max_scan: int, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("CamScanThread")
        self._max = max_scan

    def run(self) -> None:
        import cv2
        import os

        results = []
        try:
            devnull_fd = os.open(os.devnull, os.O_WRONLY)
            saved_stderr = os.dup(2)
            os.dup2(devnull_fd, 2)
            try:
                for i in range(self._max):
                    cap = cv2.VideoCapture()
                    cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 1500)
                    cap.open(i, cv2.CAP_DSHOW)
                    if cap.isOpened():
                        results.append((f"摄像头 {i}", i))
                    cap.release()
            finally:
                os.dup2(saved_stderr, 2)
                os.close(saved_stderr)
                os.close(devnull_fd)
        except OSError as exc:
            logger.debug("Camera scan output cleanup failed: %s", exc)
        self.scan_done.emit(results)


class ControlBar(QFrame):
    """
    顶部控制工具栏。

    Signals:
        start_requested (int | str):  用户请求开始推理，携带视频源（摄像头ID或文件路径）。
        stop_requested ():            用户请求停止推理。
        conf_changed (float):         置信度阈值变化。
        model_changed (str):          选择的模型路径变化。
    """

    start_requested = Signal(object)
    stop_requested = Signal()
    conf_changed = Signal(float)
    model_changed = Signal(str)
    record_requested = Signal()  # 开始/停止录制

    # 摄像头自动扫描的最大检测数（2 视频足够，筆记本最多前后置摄像头）
    _MAX_CAM_SCAN = 2

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("ControlBar")
        self._config = GUIConfigManager()
        self._layout_settings = ControlBarLayoutSettings.from_config(
            get_config_manager()
        )
        self._layout_mode: ControlBarMode | None = None
        self._responsive_ready = False
        self._running = False
        self._recording = False
        self._model_switching = False
        self._model_switching_label = ""
        self._source: int | str = 0
        self._build_ui()
        self._responsive_ready = True
        self._apply_responsive_layout(self.width(), force=True)
        # 注：启动时直接显示固定选项（摄像头 0~n），用户点「刷新」可主动扫描实际可用摄像头

    def _build_ui(self) -> None:
        layout = QHBoxLayout(self)
        self._layout = layout
        layout.setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)
        layout.setContentsMargins(12, 0, 12, 0)
        layout.setSpacing(10)

        # 应用标题
        self._title_label = QLabel("YOLO 视觉中枢")
        self._title_label.setObjectName("AppTitle")
        self._subtitle_label = QLabel("// 指挥控制台")
        self._subtitle_label.setObjectName("AppSubTitle")
        layout.addWidget(self._title_label)
        layout.addWidget(self._subtitle_label)

        self._run_state_chip = QLabel("待机")
        self._run_state_chip.setObjectName("RunStateChip")
        self._run_state_chip.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._set_run_state("待机", "idle")
        layout.addWidget(self._run_state_chip)

        layout.addSpacerItem(
            QSpacerItem(20, 0, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        )

        # 模型选择下拉框
        self._model_combo = QComboBox()
        self._model_combo.setFixedWidth(180)
        self._model_combo.setCursor(Qt.CursorShape.PointingHandCursor)
        self._model_combo.setToolTip(
            "当前推理模型，从 yolov8/weights 统一模型目录自动扫描"
        )
        self._populate_model_combo()
        self._model_combo.currentTextChanged.connect(self.model_changed.emit)
        self._model_combo.currentIndexChanged.connect(self._update_model_tooltip)
        self._model_label = QLabel("模型:")
        layout.addWidget(self._model_label)
        layout.addWidget(self._model_combo)

        self._cam_combo = QComboBox()
        self._cam_combo.setMinimumWidth(130)
        self._cam_combo.setCursor(Qt.CursorShape.PointingHandCursor)
        self._set_source_tooltip(0)
        for i in range(4):
            self._cam_combo.addItem(f"摄像头 {i}", userData=i)
        self._cam_combo.currentIndexChanged.connect(self._on_cam_changed)
        self._source_label = QLabel("推理源:")
        layout.addWidget(self._source_label)
        layout.addWidget(self._cam_combo)

        # 摄像头刷新按鈕（点击后才扫描实际可用摄像头）
        self._btn_refresh_cam = QPushButton("刷新")
        self._btn_refresh_cam.setObjectName("BtnRefreshCam")
        apply_action_button_metrics(self._btn_refresh_cam, fixed_width=60)
        self._btn_refresh_cam.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_BrowserReload)
        )
        self._btn_refresh_cam.setAccessibleName("刷新摄像头")
        self._btn_refresh_cam.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_refresh_cam.setToolTip("重新扫描可用摄像头（热插拔摄像头后点击刷新）")
        self._btn_refresh_cam.clicked.connect(self._scan_cameras)
        layout.addWidget(self._btn_refresh_cam)

        # 打开文件按钮
        self._btn_open_file = QPushButton("打开文件")
        self._btn_open_file.setObjectName("BtnSecondary")
        self._btn_open_file.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_DialogOpenButton)
        )
        self._btn_open_file.setAccessibleName("打开推理文件")
        self._btn_open_file.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_open_file.setToolTip(
            "打开视频、图片文件用于推理 (支持 mp4/avi/mov/jpg/png 等)"
        )
        self._btn_open_file.clicked.connect(self.open_media_file)
        layout.addWidget(self._btn_open_file)

        # 置信度滑块
        conf_val = int(float(self._config.get_prediction_params()["conf"]) * 100)
        self._conf_label = QLabel(f"置信度: {conf_val}%")
        self._conf_label.setFixedWidth(75)
        self._conf_label.setToolTip("当前置信度阈值")
        self._conf_slider = QSlider(Qt.Orientation.Horizontal)
        self._conf_slider.setRange(1, 99)
        self._conf_slider.setValue(conf_val)
        self._conf_slider.setFixedWidth(100)
        self._conf_slider.setToolTip("调整检测置信度阈值（越高越严格，越低召回率越高）")
        self._conf_slider.valueChanged.connect(self._on_conf_changed)
        layout.addWidget(self._conf_label)
        layout.addWidget(self._conf_slider)

        # 录制按钮
        self._btn_rec = QPushButton("录制")
        self._btn_rec.setObjectName("BtnSecondary")
        self._btn_rec.setAccessibleName("录制推理视频")
        self._btn_rec.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_rec.setToolTip("开始 / 停止录制推理视频 (Ctrl+W)")
        self._btn_rec.clicked.connect(self._on_record)
        layout.addWidget(self._btn_rec)

        # 启停按钮
        self._btn_start = QPushButton("开始")
        self._btn_start.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_start.clicked.connect(self._on_start_stop)
        self._apply_start_button_state(False)
        layout.addWidget(self._btn_start)

    @property
    def layout_mode(self) -> ControlBarMode | None:
        return self._layout_mode

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        if self._responsive_ready:
            self._apply_responsive_layout(event.size().width())

    def _apply_responsive_layout(self, width: int, *, force: bool = False) -> None:
        mode = self._layout_settings.mode(max(1, int(width)))
        if mode == self._layout_mode and not force:
            return
        self._layout_mode = mode
        metrics = self._layout_settings.metrics(mode)
        self._layout.setContentsMargins(metrics.margin_px, 0, metrics.margin_px, 0)
        self._layout.setSpacing(metrics.spacing_px)

        is_wide = mode == "wide"
        self._title_label.setVisible(mode != "narrow")
        self._subtitle_label.setVisible(is_wide)
        self._model_label.setVisible(is_wide)
        self._source_label.setVisible(is_wide)

        self._model_combo.setFixedWidth(metrics.model_width_px)
        self._cam_combo.setFixedWidth(metrics.source_width_px)
        self._conf_label.setFixedWidth(metrics.conf_label_width_px)
        self._conf_slider.setFixedWidth(metrics.slider_width_px)
        self._btn_refresh_cam.setFixedWidth(metrics.refresh_button_width_px)
        self._btn_open_file.setFixedWidth(metrics.open_button_width_px)
        self._btn_rec.setFixedWidth(metrics.record_button_width_px)
        self._btn_start.setFixedWidth(metrics.start_button_width_px)

        confidence = self._conf_slider.value()
        confidence_text = (
            f"置信度: {confidence}%"
            if is_wide
            else f"阈值 {confidence}%"
            if mode == "compact"
            else f"{confidence}%"
        )
        self._conf_label.setText(confidence_text)
        self._btn_refresh_cam.setText(
            ("扫描中" if not self._btn_refresh_cam.isEnabled() else "刷新")
            if is_wide
            else ""
        )
        self._btn_open_file.setText("打开文件" if is_wide else "")
        self._btn_rec.setText("停止录制" if self._recording else "录制")

    def _set_run_state(self, text: str, status: str) -> None:
        self._run_state_chip.setText(text)
        self._run_state_chip.setProperty("status", status)
        self._run_state_chip.style().unpolish(self._run_state_chip)
        self._run_state_chip.style().polish(self._run_state_chip)

    # ------------------------------------------------------------------
    # 私有 slot
    # ------------------------------------------------------------------

    def _populate_model_combo(self) -> None:
        """扫描 yolov8/weights 下的 .pt 文件填充下拉框。"""
        self.refresh_model_list()

    @property
    def model_switching(self) -> bool:
        return self._model_switching

    def set_model_switching(self, active: bool, model_path: str | None = None) -> None:
        self._model_switching = bool(active)
        if self._model_switching:
            model_text = str(
                model_path
                or self._model_combo.currentData()
                or self._model_combo.currentText()
            )
            self._model_switching_label = Path(model_text).name or model_text
        else:
            self._model_switching_label = ""
        self._model_combo.setEnabled(not self._model_switching)
        self._update_model_tooltip()

    def refresh_model_list(self, *, preferred_model_path: str | None = None) -> None:
        """公开接口：同步扫描模型列表（文件系统 glob 暂不到 1ms，无需后台线程）。"""
        from yolov8.utils.common.path import get_path_helper

        path_helper = get_path_helper()
        default_model = resolve_available_model_path(
            self._config, project_root=path_helper.project_root
        )
        default_name = Path(default_model).name
        prev_text = self._model_combo.currentText() or default_name
        prev_data = self._model_combo.currentData() or default_model
        target_model_path = preferred_model_path or prev_data

        weights_dir = path_helper.get_gui_ptfiles_dir()

        self._model_combo.blockSignals(True)
        self._model_combo.clear()
        seen = set()

        # 默认项排首位
        self._model_combo.addItem(default_name, userData=default_model)
        seen.add(default_name)

        # 扫描统一模型目录 yolov8/weights
        if weights_dir.is_dir():
            for pt in sorted(weights_dir.glob("*.pt")):
                if pt.name not in seen:
                    self._model_combo.addItem(
                        pt.name,
                        userData=to_unified_relative_path(pt, path_helper.project_root),
                    )
                    seen.add(pt.name)

        # 优先恢复指定模型路径，其次恢复之前的选择
        idx = -1
        for row in range(self._model_combo.count()):
            if self._model_combo.itemData(row) == target_model_path:
                idx = row
                break
        if idx < 0:
            idx = self._model_combo.findText(
                Path(str(target_model_path)).name or prev_text
            )
        if idx < 0:
            idx = self._model_combo.findText(prev_text)
        if idx >= 0:
            self._model_combo.setCurrentIndex(idx)
        self._model_combo.blockSignals(False)
        self._update_model_tooltip()

    def _update_model_tooltip(self, *_) -> None:
        """根据当前选中项的 userData（完整路径）更新 Tooltip。"""
        if self._model_switching:
            label = (
                self._model_switching_label
                or Path(str(self._model_combo.currentData() or "")).name
            )
            self._model_combo.setToolTip(f"正在切换推理模型: {label}")
            return
        full_path = self._model_combo.currentData() or ""
        self._model_combo.setToolTip(
            f"当前模型: {full_path}\n来源: yolov8/weights 统一模型目录"
        )

    def _scan_cameras(self) -> None:
        """启动后台摄像头扫描（继承式 QThread，信号跨线程最稳定）。
        若已在扫描中，直接返回，防止重复点击堆栈。
        """
        thread: _CamScanThread | None = getattr(self, "_cam_scan_thread", None)
        if thread is not None and thread.isRunning():
            return  # 扫描中，忽略重复点击

        self._cam_combo.blockSignals(True)
        self._cam_combo.clear()
        self._cam_combo.addItem("扫描中...", userData=-1)
        self._cam_combo.blockSignals(False)

        self._cam_scan_thread = _CamScanThread(self._MAX_CAM_SCAN, parent=self)
        self._cam_scan_thread.scan_done.connect(self._on_cam_scan_done)
        self._cam_scan_thread.start()
        # 您正在扫描摄像头时，禁用刷新按鈕并更改文字
        if hasattr(self, "_btn_refresh_cam"):
            self._btn_refresh_cam.setEnabled(False)
            self._btn_refresh_cam.setText("扫描中")
            self._apply_responsive_layout(self.width(), force=True)

    def _on_cam_scan_done(self, results: list) -> None:
        """扫描完毕后在主线程更新 ComboBox，并恢复刷新按鈕状态。"""
        selected_file = self._source if isinstance(self._source, str) else None
        self._cam_combo.blockSignals(True)
        self._cam_combo.clear()
        if results:
            for label, cam_id in results:
                self._cam_combo.addItem(label, userData=cam_id)
        else:
            self._cam_combo.addItem("无可用摄像头", userData=0)
        if selected_file:
            self._append_file_source(selected_file)
            self._cam_combo.setCurrentIndex(self._cam_combo.count() - 1)
        self._cam_combo.blockSignals(False)
        if selected_file is None:
            self._source = self._cam_combo.currentData() or 0
        self._set_source_tooltip(self._source)
        # 恢复刷新按鈕
        if hasattr(self, "_btn_refresh_cam"):
            self._btn_refresh_cam.setEnabled(True)
            self._btn_refresh_cam.setText("刷新")
            self._apply_responsive_layout(self.width(), force=True)

    def _on_cam_changed(self, idx: int) -> None:
        source = self._cam_combo.itemData(idx)
        if source is None:
            return
        self._source = source
        self._set_source_tooltip(source)

    @staticmethod
    def _file_source_label(path: str) -> str:
        return f"文件 · {Path(path).name}"

    def _append_file_source(self, path: str) -> None:
        self._cam_combo.addItem(self._file_source_label(path), userData=path)

    def _set_source_tooltip(self, source: int | str) -> None:
        if isinstance(source, str):
            self._cam_combo.setToolTip(f"当前文件: {source}")
        else:
            self._cam_combo.setToolTip(
                f"当前摄像头: {source}\n使用「打开文件」可选择视频或图片"
            )

    def set_source(self, source: int | str) -> None:
        """Set the active inference source and keep its visible selector in sync."""
        self._cam_combo.blockSignals(True)
        if isinstance(source, str):
            for row in range(self._cam_combo.count() - 1, -1, -1):
                if isinstance(self._cam_combo.itemData(row), str):
                    self._cam_combo.removeItem(row)
            self._append_file_source(source)
            self._cam_combo.setCurrentIndex(self._cam_combo.count() - 1)
        else:
            idx = self._cam_combo.findData(source)
            if idx < 0:
                self._cam_combo.addItem(f"摄像头 {source}", userData=source)
                idx = self._cam_combo.count() - 1
            self._cam_combo.setCurrentIndex(idx)
        self._cam_combo.blockSignals(False)
        self._source = source
        self._set_source_tooltip(source)

    def _on_open_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择视频/图片文件",
            "",
            "媒体文件 (*.mp4 *.avi *.mov *.mkv *.jpg *.jpeg *.png *.bmp)",
        )
        if path:
            self.set_source(path)

    def open_media_file(self) -> None:
        """Public entry used by the main-window quick action registry."""
        self._on_open_file()

    def _on_conf_changed(self, value: int) -> None:
        self._conf_label.setText(f"置信度: {value}%")
        if self._responsive_ready:
            self._apply_responsive_layout(self.width(), force=True)
        self.conf_changed.emit(value / 100.0)

    def _on_start_stop(self) -> None:
        if self._running:
            self._running = False
            self._apply_start_button_state(False)
            self._set_run_state("待机", "idle")
            self.stop_requested.emit()
        else:
            self._running = True
            self._apply_start_button_state(True)
            self._set_run_state("推理中", "running")
            self.start_requested.emit(self._source)

    def request_start(self) -> bool:
        """Start inference through the same state transition as the toolbar button."""
        if self._running:
            return False
        self._on_start_stop()
        return True

    def request_stop(self) -> bool:
        """Stop inference through the same state transition as the toolbar button."""
        if not self._running:
            return False
        self._on_start_stop()
        return True

    def _apply_start_button_state(self, running: bool) -> None:
        if running:
            self._btn_start.setObjectName("BtnDanger")
            self._btn_start.setText("停止")
            self._btn_start.setIcon(
                self.style().standardIcon(QStyle.StandardPixmap.SP_MediaStop)
            )
            self._btn_start.setToolTip("停止推理 (Space 键)")
        else:
            self._btn_start.setObjectName("BtnPrimary")
            self._btn_start.setText("开始")
            self._btn_start.setIcon(
                self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay)
            )
            self._btn_start.setToolTip("开始推理 (Space 键)")
        self._btn_start.style().unpolish(self._btn_start)
        self._btn_start.style().polish(self._btn_start)
        if self._responsive_ready:
            self._apply_responsive_layout(self.width(), force=True)

    def _on_record(self) -> None:
        self._recording = not self._recording
        if self._recording:
            self._btn_rec.setText("停止录制")
            self._btn_rec.setObjectName("BtnDanger")
        else:
            self._btn_rec.setText("录制")
            self._btn_rec.setObjectName("BtnSecondary")
        self._btn_rec.style().unpolish(self._btn_rec)
        self._btn_rec.style().polish(self._btn_rec)
        if self._responsive_ready:
            self._apply_responsive_layout(self.width(), force=True)
        self.record_requested.emit()

    def force_stop_record_ui(self) -> None:
        """外部调用：强制重置录制按钮状态。"""
        self._recording = False
        self._btn_rec.setText("录制")
        self._btn_rec.setObjectName("BtnSecondary")
        self._btn_rec.style().unpolish(self._btn_rec)
        self._btn_rec.style().polish(self._btn_rec)
        if self._responsive_ready:
            self._apply_responsive_layout(self.width(), force=True)

    def force_stop_ui(self) -> None:
        """外部调用：强制将按钮切回 开始 状态（线程意外停止时）。"""
        self._running = False
        self.set_model_switching(False)
        self._apply_start_button_state(False)
        self._set_run_state("待机", "idle")
