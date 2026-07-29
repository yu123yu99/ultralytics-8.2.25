#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""开放词汇检测页面。"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, QThread, QTimer
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QFileDialog, QWidget

from yolov8.gui.widgets.open_vocab_page_helpers import (
    _DetectWorker,
    describe_mode,
    draw_detection_overlay,
    format_detection_lines,
)
from yolov8.gui.widgets.operation_status import (
    STATUS_ERROR,
    STATUS_SUCCESS,
    STATUS_WARNING,
    set_status_label,
)
from yolov8.gui.widgets.open_vocab_page_sections import (
    install_open_vocab_page_sections,
)

logger = logging.getLogger(__name__)


class OpenVocabPage(QWidget):
    """零样本开放词汇检测界面。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._detector = None
        self._detect_thread: Optional[QThread] = None
        self._current_image_path: Optional[str] = None
        self._current_pixmap: Optional[QPixmap] = None
        self._display_pixmap: Optional[QPixmap] = None
        self._build_ui()
        QTimer.singleShot(500, self._init_detector)

    def _init_detector(self) -> None:
        try:
            from yolov8.models.open_vocab.yolo_world_adapter import OpenVocabDetector

            self._detector = OpenVocabDetector()
            mode = self._detector.get_mode()
            mode_text, mode_style = describe_mode(mode)
            set_status_label(
                self._mode_badge,
                f"模式: {mode_text}",
                mode_style,
            )
            set_status_label(
                self._status,
                f"检测器就绪 | 运行模式: {mode}",
                STATUS_SUCCESS,
            )
        except Exception as exc:
            set_status_label(
                self._mode_badge,
                "模式: 不可用",
                STATUS_ERROR,
            )
            set_status_label(
                self._status,
                f"检测器初始化失败: {exc}",
                STATUS_ERROR,
            )
            logger.error("[OpenVocabPage] Failed to initialize detector: %s", exc)

    def _on_pick_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择图片",
            "",
            "图片文件 (*.jpg *.jpeg *.png *.bmp *.webp)",
        )
        if not path:
            return

        self._current_image_path = path
        self._img_lbl.setText(f"已选择: {Path(path).name}")

        pixmap = QPixmap(path)
        if not pixmap.isNull():
            self._current_pixmap = pixmap
            self._display_pixmap = pixmap
            self._show_pixmap(pixmap)

        self._detect_btn.setEnabled(True)

    def _on_detect(self) -> None:
        if not self._current_image_path:
            return
        if self._detector is None:
            set_status_label(
                self._status,
                "检测器尚不可用。",
                STATUS_ERROR,
            )
            return
        if self._detect_thread and self._detect_thread.isRunning():
            return

        raw_text = (
            self._vocab_edit.toPlainText()
            .replace("，", ",")
            .replace(";", ",")
        )
        texts = [text.strip() for text in raw_text.split(",") if text.strip()]
        if not texts:
            set_status_label(
                self._status,
                "请先输入一个或多个目标提示词。",
                STATUS_WARNING,
            )
            return

        self._detect_btn.setEnabled(False)
        self._progress.setVisible(True)
        self._result_log.clear()
        preview = ", ".join(texts[:3])
        if len(texts) > 3:
            preview += "..."
        self._status.setText(f"正在检测: {preview}")

        worker = _DetectWorker(
            self._current_image_path,
            texts,
            self._conf_spin.value(),
            self._detector,
        )
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.result_ready.connect(self._on_result_ready)
        worker.error_occurred.connect(self._on_detect_error)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(self._on_detect_finished)
        self._detect_thread = thread
        thread.start()

    def _on_detect_finished(self) -> None:
        self._detect_btn.setEnabled(True)
        self._progress.setVisible(False)
        self._detect_thread = None

    def _on_result_ready(self, detections: list, mode: str) -> None:
        self._result_log.setPlainText(format_detection_lines(detections))
        self._box_count_lbl.setText(f"检测结果数: {len(detections)}")
        self._canvas_title.setText(f"预览 | {mode}")

        if self._current_pixmap is not None:
            if detections:
                annotated = draw_detection_overlay(self._current_pixmap.copy(), detections)
                self._display_pixmap = annotated
                self._show_pixmap(annotated)
            else:
                self._display_pixmap = self._current_pixmap
                self._show_pixmap(self._current_pixmap)

        set_status_label(
            self._status,
            f"检测完成 | 匹配 {len(detections)} 个目标 | 模式: {mode}",
            STATUS_SUCCESS,
        )

    def _on_detect_error(self, msg: str) -> None:
        set_status_label(
            self._status,
            f"检测失败: {msg}",
            STATUS_ERROR,
        )

    def _show_pixmap(self, pixmap: QPixmap) -> None:
        scaled = pixmap.scaled(
            self._canvas.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._canvas.setPixmap(scaled)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._display_pixmap is not None:
            self._show_pixmap(self._display_pixmap)


install_open_vocab_page_sections(OpenVocabPage)


__all__ = ["OpenVocabPage"]
