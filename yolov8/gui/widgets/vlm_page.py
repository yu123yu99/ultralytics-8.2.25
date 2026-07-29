#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""VLM 多模态分析页面。"""
from __future__ import annotations

import base64
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Optional

from PySide6.QtWidgets import QFileDialog, QWidget

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.utils.text_edit import append_plain_text
from yolov8.gui.widgets.gui_defaults import get_gui_default, get_gui_int_default
from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.gui.widgets.vlm_page_helpers import _VLMThread
from yolov8.gui.widgets.vlm_page_sections import install_vlm_page_sections
from yolov8.utils.common.path import get_path_helper

logger = logging.getLogger(__name__)

_TEMP_ARTIFACT_KEYS = {
    "live_frame": ("live_frame_prefix", "live_frame_extension"),
    "mosaic": ("mosaic_prefix", "mosaic_extension"),
}

_VLM_TOAST_CONFIG_KEYS = {
    "start": "toast_start_duration_ms",
    "success": "toast_success_duration_ms",
    "warning": "toast_warning_duration_ms",
    "error": "toast_error_duration_ms",
    "info": "toast_info_duration_ms",
}


class VLMPage(QWidget):
    """图片与时序上下文多模态分析页面。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._config = GUIConfigManager()
        self._thread: Optional[_VLMThread] = None
        self._image_path = ""
        self._temporal_ctx = None
        self._push_counter = 0
        self._build_ui()

    def _on_choose_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            self._default_string("image_dialog_title"),
            self._default_string("image_dialog_default_dir"),
            self._default_string("image_dialog_filters"),
        )
        if path:
            self._image_path = path
            self._img_lbl.setText(Path(path).name)

    def feed_pixmap(self, pixmap, detections: Optional[list] = None) -> None:
        """接收实时推理画面，并保存为当前 VLM 输入。"""
        try:
            tmp = self._new_temp_artifact_path("live_frame")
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
            self._show_vlm_toast(
                "请先启动实时推理或选择一张图片",
                "WARN",
                "warning",
            )

    def _on_temporal_analyze(self) -> None:
        ctx = self._get_temporal_ctx()
        if ctx.frame_count == 0:
            self._show_vlm_toast(
                "暂无时序上下文，请先运行一段时间的实时推理。",
                "WARN",
                "warning",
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

                tmp = self._new_temp_artifact_path("mosaic")
                if cv2.imwrite(str(tmp), mosaic):
                    mosaic_path = str(tmp)
            except Exception as exc:
                logger.warning("Failed to create temporal-analysis mosaic: %s", exc)

        image_path = mosaic_path or self._image_path
        if not image_path:
            self._show_vlm_toast(
                "暂无可用于分析的图片。",
                "WARN",
                "warning",
            )
            return

        self._launch_vlm(image_path, prompt, mosaic_path=mosaic_path)

    def _push_to_temporal_context(self, img_path: Path, detections: list) -> None:
        try:
            from yolov8.vlm.temporal_context import FrameSnapshot

            jpeg_b64 = base64.b64encode(img_path.read_bytes()).decode()
            snapshot = FrameSnapshot(
                ts=time.time(),
                frame_id=self._push_counter,
                detections=detections,
                jpeg_b64=jpeg_b64,
            )
            self._push_counter += 1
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

    @staticmethod
    def _default_string(key: str) -> str:
        return str(get_gui_default(f"vlm_page.{key}"))

    @staticmethod
    def _default_int(key: str) -> int:
        return int(get_gui_int_default(f"vlm_page.{key}"))

    def _temp_artifact_extension(self, artifact_type: str) -> str:
        _, extension_key = _TEMP_ARTIFACT_KEYS[artifact_type]
        extension = self._default_string(extension_key)
        if extension and not extension.startswith("."):
            extension = f".{extension}"
        return extension

    def _new_temp_artifact_path(self, artifact_type: str) -> Path:
        prefix_key, _ = _TEMP_ARTIFACT_KEYS[artifact_type]
        temp_dir = get_path_helper().get_temp_cache_dir(create=True)
        fd, path = tempfile.mkstemp(
            prefix=self._default_string(prefix_key),
            suffix=self._temp_artifact_extension(artifact_type),
            dir=str(temp_dir),
        )
        os.close(fd)
        return Path(path)

    def _text_preview(self, text: str, key: str) -> str:
        value = str(text)
        limit = max(1, self._default_int(key))
        suffix = "..." if len(value) > limit else ""
        return f"{value[:limit]}{suffix}"

    def _vlm_toast_duration_ms(self, toast_name: str) -> int:
        return self._default_int(_VLM_TOAST_CONFIG_KEYS[toast_name])

    def _show_vlm_toast(self, message: str, level: str, toast_name: str) -> None:
        ToastNotification.show_message(
            message,
            level=level,
            duration_ms=self._vlm_toast_duration_ms(toast_name),
        )

    def _on_clear_context(self) -> None:
        if self._temporal_ctx:
            self._temporal_ctx.clear()
        self._frame_count_lbl.setText("已缓存: 0 帧")
        self._show_vlm_toast("时序上下文已清空", "INFO", "info")

    def _on_send(self) -> None:
        if not self._image_path or not Path(self._image_path).exists():
            self._show_vlm_toast(
                "请先选择有效图片",
                "WARN",
                "warning",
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
        self._append_result_text(
            f"\n======= [{backend.upper()}] =======\n"
            f"图片: {Path(image_path).name}\n"
            f"提示词: {self._text_preview(prompt, 'prompt_preview_max_chars')}\n"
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
        self._show_vlm_toast(
            f"VLM [{backend}] 请求已启动",
            "INFO",
            "start",
        )

    def _on_result(self, text: str) -> None:
        self._append_result_text(f"{text}\n")

        self._show_vlm_toast("VLM 分析完成", "OK", "success")

    def _append_result_text(self, text: str) -> None:
        append_plain_text(self._result_edit, text)

    def _on_error(self, msg: str) -> None:
        self._append_result_text(f"[错误] {msg}\n")
        self._show_vlm_toast(
            f"VLM 错误: {self._text_preview(msg, 'error_message_max_chars')}",
            "ERROR",
            "error",
        )

    def _on_finished(self) -> None:
        self._btn_send.setEnabled(True)
        self._status_lbl.setText("就绪")
        self._thread = None


install_vlm_page_sections(VLMPage)


__all__ = ["VLMPage"]
