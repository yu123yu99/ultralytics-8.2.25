#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VLM 多后端路由器 — 由VLM智能体维护
统一接入 Gemini / Claude / LLaVA 三个后端，支持懒加载和故障转移。
所有 API Key 通过 config.yaml 读取，严禁硬编码。
"""

from __future__ import annotations

import logging
import math
import time
from typing import TYPE_CHECKING, Dict, Optional

from yolov8.utils.common.env_config import ConfigManager

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from yolov8.vlm.vlm_schema import VLMRequest, VLMResponse, VLMBackend


def _coerce_retry_count(value, default: int = 3) -> int:
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    return max(0, int(number))


def _coerce_backend(value) -> Optional["VLMBackend"]:
    from yolov8.vlm.vlm_schema import VLMBackend

    if isinstance(value, VLMBackend):
        return value
    if value is None:
        return None
    try:
        return VLMBackend(str(value).strip().lower())
    except ValueError:
        return None


class VLMRouter:
    """多后端路由：自动选择后端，支持故障转移。

    消费方调用 query(request) 即可，路由细节透明。
    """

    def __init__(self, cfg: ConfigManager) -> None:
        self.cfg = cfg
        self._backends: Dict[str, object] = {}

    def _resolve_backend_enum(self) -> "VLMBackend":
        """从配置读取默认后端枚举值。"""
        from yolov8.vlm.vlm_schema import VLMBackend
        backend_name = self.cfg.get("vlm.default_backend", "llava")
        backend = _coerce_backend(backend_name)
        if backend is None:
            logger.warning(f"未知 VLM 后端: {backend_name}，回退至 llava")
            return VLMBackend.LLAVA
        return backend

    def _get_backend(self, backend: "VLMBackend"):
        """懒加载后端实例，避免启动时全量初始化。"""
        from yolov8.vlm.vlm_schema import VLMBackend
        key = backend.value
        if key not in self._backends:
            if backend == VLMBackend.GEMINI:
                from yolov8.vlm.gemini_backend import GeminiBackend
                self._backends[key] = GeminiBackend(self.cfg)
            elif backend == VLMBackend.CLAUDE:
                from yolov8.vlm.claude_backend import ClaudeBackend
                self._backends[key] = ClaudeBackend(self.cfg)
            elif backend == VLMBackend.OPENAI:
                from yolov8.vlm.openai_backend import OpenAIBackend

                self._backends[key] = OpenAIBackend(self.cfg)
            else:  # LLAVA or fallback
                from yolov8.vlm.llava_backend import LLaVABackend
                self._backends[key] = LLaVABackend(self.cfg)
        return self._backends[key]

    def query(self, request: "VLMRequest") -> "VLMResponse":
        """执行 VLM 查询，支持退避重试和故障转移。

        返回值必须是 VLMResponse 对象（统一数据结构），不得直接透传原始 API 响应。

        Args:
            request: VLMRequest 标准请求对象

        Returns:
            VLMResponse: 包含 success/detections/latency_ms 等字段的标准响应
        """
        from yolov8.vlm.vlm_schema import VLMBackend, VLMResponse
        backend = (
            _coerce_backend(getattr(request, "backend", None))
            or self._resolve_backend_enum()
        )

        max_retries = _coerce_retry_count(
            self.cfg.get("vlm.max_retries", 3),
            3,
        )
        t0 = time.perf_counter()

        last_err = None
        # 针对云端 API (Gemini/Claude) 进行重试，本地 LLaVA 无需进行网络指数重试
        is_cloud = backend in (VLMBackend.GEMINI, VLMBackend.CLAUDE)
        attempts = max_retries if is_cloud else 0

        for attempt in range(attempts + 1):
            try:
                if attempt > 0:
                    # 指数退避等待时间：0.5s, 1s, 2s ...
                    wait_time = 0.5 * (2 ** (attempt - 1))
                    logger.warning(f"VLM 后端 [{backend.value}] 上次请求失败，正在进行第 {attempt}/{max_retries} 次重试，等待 {wait_time} 秒...")
                    time.sleep(wait_time)

                result: VLMResponse = self._get_backend(backend).query(request)
                if result.success:
                    result.latency_ms = round((time.perf_counter() - t0) * 1000, 2)
                    return result
                else:
                    raise RuntimeError(result.error_message or "后端返回失败状态")
            except Exception as e:
                last_err = e
                logger.warning(f"VLM 后端 [{backend.value}] 尝试 {attempt + 1}/{attempts + 1} 失败: {e}")

        # ── 故障转移 (Fallback) ──
        if backend != VLMBackend.LLAVA:
            logger.warning(f"VLM 主后端 [{backend.value}] 完全失效，尝试故障转移到本地备份 [llava] ...")
            try:
                from dataclasses import replace

                fallback_request = replace(request, backend=VLMBackend.LLAVA)
                result = self._get_backend(VLMBackend.LLAVA).query(fallback_request)
                result.latency_ms = round((time.perf_counter() - t0) * 1000, 2)
                return result
            except Exception as fallback_err:
                logger.error(f"本地故障转移也失败: {fallback_err}")
                last_err = fallback_err

        return VLMResponse(
            success=False,
            backend=backend,
            raw_text="",
            detections=[],
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            error_message=f"主后端与故障转移均不可用。主错误: {last_err}",
        )


# ── 向后兼容别名：供测试通过 'from .vlm_router import VLMCloudRouter' 导入 ──
VLMCloudRouter = VLMRouter
