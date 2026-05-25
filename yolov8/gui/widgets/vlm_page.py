#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""VLM 多模态分析页面。"""
from __future__ import annotations

import base64
import logging
import tempfile
import time
from pathlib import Path
from typing import Optional

from PySide6.QtWidgets import QFileDialog, QWidget

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.gui.widgets.vlm_page_helpers import _VLMThread
from yolov8.gui.widgets.vlm_page_sections import install_vlm_page_sections

logger = logging.getLogger(__name__)


class VLMPage(QWidget):
    """图片与时序上下文多模态分析页面。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._config = GUIConfigManager()
        self._thread: Optional[_VLMThread] = None
        self._image_path = ""
        self._temporal_ctx = None
        self._build_ui()

    def _on_choose_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择图片",
            "",
            "图片文件 (*.png *.jpg *.jpeg *.bmp *.webp)",
        )
        if path:
            self._image_path = path
            self._img_lbl.setText(Path(path).name)

    def feed_pixmap(self, pixmap, detections: Optional[list] = None) -> None:
        """接收实时推理画面，并保存为当前 VLM 输入。"""
        try:
            tmp = Path(tempfile.mktemp(suffix=".png"))
            if pixmap.save(str(tmp)):
                self._image_path = str(tmp)
                self._img_lbl.setText(f"[实时帧] {tmp.name}")
                self._push_to_temporal_context(tmp, detections or [])
        except Exception as exc:
            logger.debug("feed_pixmap failed: %s", exc)

    def set_live_mode(self, enabled: bool) -> None:
        """启用或禁用当前实时帧分析。"""
        self._btn_analyze_frame.setEnabled(enabled)

    def _on_analyze_frame_clicked(self) -> None:
        frame_req = getattr(self, "_frame_request_signal", None)
        if frame_req is not None:
            frame_req.emit()
            return

        if self._image_path:
            self._on_send()
        else:
            ToastNotification.show_message(
                "请先启动实时推理或选择一张图片",
                level="WARN",
            )

    def _on_temporal_analyze(self) -> None:
        ctx = self._get_temporal_ctx()
        if ctx.frame_count == 0:
            ToastNotification.show_message(
                "暂无时序上下文，请先运行一段时间的实时推理。",
                level="WARN",
            )
            return

        user_prompt = self._prompt_edit.toPlainText().strip() or (
            "请分析最近的场景变化，并报告异常目标或风险行为。"
        )
        prompt = ctx.build_temporal_prompt(user_prompt)

        mosaic = ctx.build_keyframe_mosaic()
        mosaic_path = None
        if mosaic is not None:
            try:
                import cv2

                tmp = Path(tempfile.mktemp(suffix="_mosaic.jpg"))
                cv2.imwrite(str(tmp), mosaic)
                mosaic_path = str(tmp)
            except Exception:
                pass

        image_path = mosaic_path or self._image_path
        if not image_path:
            ToastNotification.show_message(
                "暂无可用于分析的图片。",
                level="WARN",
            )
            return

        self._launch_vlm(image_path, prompt, mosaic_path=mosaic_path)

    def _push_to_temporal_context(self, img_path: Path, detections: list) -> None:
        try:
            from yolov8.vlm.temporal_context import FrameSnapshot

            jpeg_b64 = base64.b64encode(img_path.read_bytes()).decode()
            snapshot = FrameSnapshot(
                ts=time.time(),
                frame_id=getattr(self, "_push_counter", 0),
                detections=detections,
                jpeg_b64=jpeg_b64,
            )
            setattr(self, "_push_counter", getattr(self, "_push_counter", 0) + 1)
            ctx = self._get_temporal_ctx()
            ctx.push(snapshot)
            self._frame_count_lbl.setText(f"已缓存: {ctx.frame_count} 帧")
        except Exception as exc:
            logger.debug("push_temporal failed: %s", exc)

    def _get_temporal_ctx(self):
        if self._temporal_ctx is None:
            from yolov8.vlm.temporal_context import TemporalContextManager

            self._temporal_ctx = TemporalContextManager(
                window_sec=float(self._window_spin.value())
            )
        else:
            self._temporal_ctx._window_sec = float(self._window_spin.value())
        return self._temporal_ctx

    def _on_clear_context(self) -> None:
        if self._temporal_ctx:
            self._temporal_ctx.clear()
        self._frame_count_lbl.setText("已缓存: 0 帧")
        ToastNotification.show_message("时序上下文已清空", level="INFO")

    def _on_send(self) -> None:
        if not self._image_path or not Path(self._image_path).exists():
            ToastNotification.show_message(
                "请先选择有效图片",
                level="WARN",
            )
            return

        prompt = self._prompt_edit.toPlainText().strip() or (
            "请描述图片中的检测目标，并总结当前场景。"
        )
        self._launch_vlm(self._image_path, prompt)

    def _launch_vlm(
        self,
        image_path: str,
        prompt: str,
        mosaic_path: Optional[str] = None,
    ) -> None:
        if self._thread and self._thread.isRunning():
            return

        backend = self._backend_combo.currentText()
        api_key = self._api_key_edit.text().strip()

        self._status_lbl.setText("分析中...")
        self._btn_send.setEnabled(False)
        self._result_edit.append(
            f"\n======= [{backend.upper()}] =======\n"
            f"图片: {Path(image_path).name}\n"
            f"提示词: {prompt[:80]}{'...' if len(prompt) > 80 else ''}\n"
        )

        self._thread = _VLMThread(
            image_path=image_path,
            prompt=prompt,
            backend=backend,
            api_key=api_key,
            mosaic_path=mosaic_path,
            parent=self,
        )
        self._thread.result_ready.connect(self._on_result)
        self._thread.error_occurred.connect(self._on_error)
        self._thread.finished.connect(self._on_finished)
        self._thread.start()
        ToastNotification.show_message(
            f"VLM [{backend}] 请求已启动",
            level="INFO",
        )

    def _on_result(self, text: str) -> None:
        self._result_edit.append(f"{text}\n")
        scrollbar = self._result_edit.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())
        ToastNotification.show_message("VLM 分析完成", level="OK")

    def _on_error(self, msg: str) -> None:
        self._result_edit.append(
            f"<span style='color:#EF4444'>[错误] {msg}</span>\n"
        )
        ToastNotification.show_message(f"VLM 错误: {msg[:40]}", level="ERROR")

    def _on_finished(self) -> None:
        self._btn_send.setEnabled(True)
        self._status_lbl.setText("就绪")
        self._thread = None


install_vlm_page_sections(VLMPage)


__all__ = ["VLMPage"]
