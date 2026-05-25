#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""VLMPage 的工作线程辅助模块。"""
from __future__ import annotations

import logging
import os
from typing import Optional

from PySide6.QtCore import QThread, Signal

logger = logging.getLogger(__name__)

_BACKENDS = ["gemini", "openai", "claude", "minicpm", "llava", "mock"]
_PROMPT_PRESETS = [
    (
        "描述场景",
        "请详细描述画面场景，并总结主要检测目标。",
    ),
    (
        "安全复核",
        "请检查画面中是否存在异常、危险源或安全风险，并说明判断依据。",
    ),
    (
        "统计目标",
        "请统计可见目标数量，并总结它们在画面中的分布情况。",
    ),
]


class _VLMThread(QThread):
    """在后台线程中执行 VLM 请求。"""

    result_ready = Signal(str)
    error_occurred = Signal(str)

    def __init__(
        self,
        image_path: str,
        prompt: str,
        backend: str,
        api_key: str,
        mosaic_path: Optional[str] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.image_path = image_path
        self.prompt = prompt
        self.backend = backend
        self.api_key = api_key
        self.mosaic_path = mosaic_path

    def run(self) -> None:
        try:
            env_map = {
                "openai": "OPENAI_API_KEY",
                "gemini": "GOOGLE_API_KEY",
                "claude": "ANTHROPIC_API_KEY",
            }
            if self.api_key and self.backend in env_map:
                os.environ[env_map[self.backend]] = self.api_key

            from yolov8.vlm.vlm_manager import APIBackend, MockBackend

            if self.backend in ("openai", "gemini", "claude"):
                vlm = APIBackend(api_type=self.backend, api_key=self.api_key or None)
            else:
                vlm = MockBackend()

            vlm.load_model()
            image = self.mosaic_path or self.image_path
            result = vlm.analyze_image(image, self.prompt)
            self.result_ready.emit(result)
        except Exception as exc:
            logger.error("VLMThread error: %s", exc, exc_info=True)
            self.error_occurred.emit(str(exc))


__all__ = ["_BACKENDS", "_PROMPT_PRESETS", "_VLMThread"]
