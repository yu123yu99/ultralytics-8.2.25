#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Hardware batch-capacity and end-to-end latency profiling."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

logger = logging.getLogger(__name__)

CancelCheck = Callable[[], bool]


class ProfilingCancelled(RuntimeError):
    """Raised when a cooperative profiling cancellation is requested."""


class HardwareProfiler:
    """Profile one model on a validated CPU or CUDA device."""

    def __init__(self, model_path: str, device: str = "auto") -> None:
        if not str(model_path).strip():
            raise ValueError("模型路径不能为空")

        self.model_path = str(model_path)
        self.device = str(device).strip().lower() or "auto"

    @staticmethod
    def _check_cancelled(should_cancel: CancelCheck | None) -> None:
        if should_cancel is not None and should_cancel():
            raise ProfilingCancelled("硬件性能分析已取消")

    def _resolve_device(self) -> torch.device:
        value = self.device
        if value == "auto":
            value = "cuda:0" if torch.cuda.is_available() else "cpu"
        elif value == "cuda":
            value = "cuda:0"
        elif value.isdigit():
            value = f"cuda:{int(value)}"

        if value == "cpu":
            return torch.device("cpu")
        if not value.startswith("cuda:"):
            raise ValueError(f"不支持的性能分析设备: {self.device}")
        if not torch.cuda.is_available():
            raise RuntimeError("当前环境未检测到可用 CUDA 设备")

        try:
            index = int(value.split(":", 1)[1])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"无效的 CUDA 设备: {self.device}") from exc
        device_count = int(torch.cuda.device_count())
        if index < 0 or index >= device_count:
            raise ValueError(
                f"CUDA 设备索引 {index} 超出范围，当前可用设备数: {device_count}"
            )
        return torch.device(f"cuda:{index}")

    @staticmethod
    def _synchronize(device: torch.device) -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    @staticmethod
    def _empty_cache(device: torch.device) -> None:
        if device.type == "cuda":
            torch.cuda.empty_cache()

    @staticmethod
    def _is_out_of_memory(exc: BaseException) -> bool:
        out_of_memory_type = getattr(torch.cuda, "OutOfMemoryError", None)
        if out_of_memory_type is not None and isinstance(exc, out_of_memory_type):
            return True
        message = str(exc).lower()
        return isinstance(exc, MemoryError) or any(
            marker in message for marker in ("out of memory", "not enough memory")
        )

    def _load_model(self, device: torch.device) -> tuple[Any, Any]:
        from yolov8.utils.model_manager import model_manager

        model = model_manager.get_model(self.model_path, device=str(device))
        raw_model = getattr(model, "model", None)
        nested_model = getattr(raw_model, "model", None)
        if nested_model is not None and callable(
            getattr(nested_model, "parameters", None)
        ):
            raw_model = nested_model
        if raw_model is None:
            raise RuntimeError("当前模型未提供可用于批量压测的底层网络")
        raw_model.to(device)
        raw_model.eval()
        return model, raw_model

    def _attempt_batch(
        self,
        raw_model: Any,
        *,
        batch_size: int,
        imgsz: int,
        dtype: torch.dtype,
        device: torch.device,
        should_cancel: CancelCheck | None,
    ) -> bool:
        self._check_cancelled(should_cancel)
        dummy_input = None
        output = None
        try:
            with torch.inference_mode():
                dummy_input = torch.zeros(
                    (batch_size, 3, imgsz, imgsz),
                    device=device,
                    dtype=dtype,
                )
                output = raw_model(dummy_input)
                self._synchronize(device)
            return True
        except (MemoryError, RuntimeError) as exc:
            if self._is_out_of_memory(exc):
                logger.warning("Batch=%s 触发内存不足保护", batch_size)
                return False
            raise RuntimeError(f"硬件或底层推理错误: {exc}") from exc
        finally:
            del output
            del dummy_input
            self._empty_cache(device)

    def profile_max_batch_size(
        self,
        imgsz: int,
        start_batch: int,
        max_limit: int,
        growth_factor: float,
        should_cancel: CancelCheck | None = None,
    ) -> dict[str, int | str]:
        """Find the exact safe batch size within ``max_limit``."""
        imgsz = int(imgsz)
        start_batch = int(start_batch)
        max_limit = int(max_limit)
        growth_factor = float(growth_factor)
        if imgsz <= 0:
            raise ValueError("输入尺寸必须大于 0")
        if start_batch < 1 or max_limit < start_batch:
            raise ValueError("批量起始值必须在 [1, 最大上限] 范围内")
        if not math.isfinite(growth_factor) or growth_factor <= 1.0:
            raise ValueError("批量增长倍率必须是大于 1 的有限数")

        self._check_cancelled(should_cancel)
        device = self._resolve_device()
        _, raw_model = self._load_model(device)
        try:
            try:
                dtype = next(raw_model.parameters()).dtype
            except StopIteration as exc:
                raise RuntimeError("模型不包含可用于压测的参数") from exc

            if not self._attempt_batch(
                raw_model,
                batch_size=1,
                imgsz=imgsz,
                dtype=dtype,
                device=device,
                should_cancel=should_cancel,
            ):
                raise RuntimeError("模型在 Batch=1 时已触发内存不足")

            logger.info(
                "开始批量上限压测: device=%s, imgsz=%s, max_limit=%s",
                device,
                imgsz,
                max_limit,
            )
            max_success = 0
            first_failure: int | None = None
            current_batch = start_batch

            while current_batch <= max_limit:
                self._check_cancelled(should_cancel)
                if self._attempt_batch(
                    raw_model,
                    batch_size=current_batch,
                    imgsz=imgsz,
                    dtype=dtype,
                    device=device,
                    should_cancel=should_cancel,
                ):
                    max_success = current_batch
                    if current_batch == max_limit:
                        break
                    next_batch = max(
                        current_batch + 1,
                        math.ceil(current_batch * growth_factor),
                    )
                    current_batch = min(max_limit, next_batch)
                    continue
                first_failure = current_batch
                break

            if first_failure is not None:
                low = max_success + 1 if max_success else 1
                high = first_failure - 1
                while low <= high:
                    self._check_cancelled(should_cancel)
                    candidate = (low + high) // 2
                    if self._attempt_batch(
                        raw_model,
                        batch_size=candidate,
                        imgsz=imgsz,
                        dtype=dtype,
                        device=device,
                        should_cancel=should_cancel,
                    ):
                        max_success = candidate
                        low = candidate + 1
                    else:
                        first_failure = min(first_failure, candidate)
                        high = candidate - 1

            return {
                "max_safe_batch_size": max_success,
                "max_tried_batch_size": (
                    first_failure if first_failure is not None else "LIMIT_REACHED"
                ),
                "imgsz": imgsz,
                "device": str(device),
            }
        finally:
            self._empty_cache(device)

    def profile_latency_breakdown(
        self,
        imgsz: int,
        num_iters: int,
        warmup_iters: int,
        should_cancel: CancelCheck | None = None,
    ) -> dict[str, float | int | str]:
        """Collect average Ultralytics preprocessing, inference and postprocessing latency."""
        imgsz = int(imgsz)
        num_iters = int(num_iters)
        warmup_iters = int(warmup_iters)
        if imgsz <= 0:
            raise ValueError("输入尺寸必须大于 0")
        if num_iters < 1 or warmup_iters < 0:
            raise ValueError("延迟采样次数必须大于 0，预热次数不能为负数")

        self._check_cancelled(should_cancel)
        device = self._resolve_device()
        model, _ = self._load_model(device)
        dummy_img = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
        predict_kwargs = {
            "stream": False,
            "verbose": False,
            "device": str(device),
        }

        for _ in range(warmup_iters):
            self._check_cancelled(should_cancel)
            model(dummy_img, **predict_kwargs)

        pre_times: list[float] = []
        inf_times: list[float] = []
        post_times: list[float] = []
        for _ in range(num_iters):
            self._check_cancelled(should_cancel)
            results = model(dummy_img, **predict_kwargs)
            if not results:
                continue
            speed = getattr(results[0], "speed", None)
            if not isinstance(speed, dict):
                continue
            try:
                values = (
                    float(speed.get("preprocess", 0.0)),
                    float(speed.get("inference", 0.0)),
                    float(speed.get("postprocess", 0.0)),
                )
            except (TypeError, ValueError) as exc:
                raise RuntimeError("模型返回了无效的延迟数据") from exc
            if any(value < 0 or not math.isfinite(value) for value in values):
                raise RuntimeError("模型返回了无效的延迟数据")
            pre_times.append(values[0])
            inf_times.append(values[1])
            post_times.append(values[2])

        if not pre_times:
            raise RuntimeError("未采集到有效的延迟样本")

        avg_pre = sum(pre_times) / len(pre_times)
        avg_inf = sum(inf_times) / len(inf_times)
        avg_post = sum(post_times) / len(post_times)
        total_ms = avg_pre + avg_inf + avg_post
        total_fps = 1000.0 / total_ms if total_ms > 0 else 0.0
        return {
            "avg_preprocess_ms": avg_pre,
            "avg_inference_ms": avg_inf,
            "avg_postprocess_ms": avg_post,
            "total_ms_per_frame": total_ms,
            "simulated_fps": total_fps,
            "sample_count": len(pre_times),
            "device": str(device),
        }


__all__ = ["HardwareProfiler", "ProfilingCancelled"]
