#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""逐层推理性能分析引擎。"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import time
from typing import Any

from PySide6.QtCore import QThread, Signal

from yolov8.utils.common.standardized_logger import get_logger

logger = get_logger(__name__)


class ProfilingCancelledError(RuntimeError):
    """Raised when a profiling run receives a cooperative stop request."""


class LayerStat:
    """单层性能统计。"""

    __slots__ = ("name", "type_name", "params", "latency_ms", "output_shape")

    def __init__(
        self,
        name: str,
        type_name: str,
        params: int,
        latency_ms: float,
        output_shape: str,
    ) -> None:
        self.name = name
        self.type_name = type_name
        self.params = params
        self.latency_ms = latency_ms
        self.output_shape = output_shape


def _count_params(module) -> int:
    return sum(parameter.numel() for parameter in module.parameters(recurse=False))


def _raise_if_cancelled(should_cancel: Callable[[], bool] | None) -> None:
    if should_cancel is not None and should_cancel():
        raise ProfilingCancelledError("性能分析已取消")


def _resolve_device(torch, device_str: str):
    requested = str(device_str or "").strip().lower()
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cpu":
        return torch.device("cpu")
    if requested.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("已选择 CUDA，但当前环境未检测到可用 CUDA 设备")
        try:
            return torch.device(requested)
        except (RuntimeError, ValueError) as exc:
            raise ValueError(f"无效的 CUDA 设备: {device_str}") from exc
    raise ValueError(f"不支持的性能分析设备: {device_str}")


def _validate_profile_request(
    model_path: str,
    input_size: tuple[int, int, int, int],
    warmup: int,
    repeat: int,
) -> Path:
    path = Path(model_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"模型文件不存在: {path}")
    if len(input_size) != 4 or any(int(value) <= 0 for value in input_size):
        raise ValueError(f"输入尺寸必须是四个正整数，当前值: {input_size}")
    if int(warmup) < 0:
        raise ValueError("预热次数不能小于 0")
    if int(repeat) <= 0:
        raise ValueError("采样次数必须大于 0")
    return path


def _extract_model(checkpoint: Any, torch):
    if isinstance(checkpoint, dict):
        model = checkpoint.get("ema")
        if model is None:
            model = checkpoint.get("model")
        if model is None:
            raise ValueError("checkpoint 中未找到 'model' 或 'ema'，无法执行逐层分析")
    else:
        model = checkpoint

    if not isinstance(model, torch.nn.Module):
        wrapped_model = getattr(model, "model", None)
        if isinstance(wrapped_model, torch.nn.Module):
            model = wrapped_model
    if not isinstance(model, torch.nn.Module):
        raise TypeError(f"权重中未包含可执行的 torch.nn.Module，实际类型: {type(model)!r}")
    return model.float() if hasattr(model, "float") else model


def _output_shape(output: Any) -> str:
    try:
        if hasattr(output, "shape"):
            return str(tuple(output.shape))
        if isinstance(output, (list, tuple)) and output and hasattr(output[0], "shape"):
            return str(tuple(output[0].shape))
    except (AttributeError, TypeError, ValueError):
        pass
    return "N/A"


def profile_model(
    model_path: str,
    input_size: tuple[int, int, int, int],
    warmup: int,
    repeat: int,
    device_str: str,
    should_cancel: Callable[[], bool] | None = None,
    checkpoint_loader: Callable[..., Any] | None = None,
) -> list[LayerStat]:
    """分析叶子层平均延迟，并按延迟降序返回。"""
    import torch

    if checkpoint_loader is None:
        from yolov8.utils.security import safe_torch_load

        checkpoint_loader = safe_torch_load

    path = _validate_profile_request(model_path, input_size, warmup, repeat)
    device = _resolve_device(torch, device_str)
    _raise_if_cancelled(should_cancel)
    logger.info("[Profiler] 加载模型: %s, device=%s", path, device)

    checkpoint = checkpoint_loader(str(path), map_location=device, weights_only=False)
    _raise_if_cancelled(should_cancel)
    model = _extract_model(checkpoint, torch)
    model.eval().to(device)
    dummy = torch.zeros(*(int(value) for value in input_size), device=device)

    for _ in range(int(warmup)):
        _raise_if_cancelled(should_cancel)
        with torch.no_grad():
            model(dummy)
        _raise_if_cancelled(should_cancel)

    leaf_modules = [
        (name, module)
        for name, module in model.named_modules()
        if name and not any(module.children())
    ]
    if not leaf_modules:
        leaf_modules = [("model", model)]

    timings: dict[str, list[float]] = {}
    shapes: dict[str, str] = {}
    hooks = []

    def make_pre_hook(name: str):
        def pre_hook(_module, _inputs) -> None:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            timings.setdefault(name, []).append(-time.perf_counter())

        return pre_hook

    def make_post_hook(name: str):
        def post_hook(_module, _inputs, output) -> None:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            timings[name][-1] += time.perf_counter()
            shapes[name] = _output_shape(output)

        return post_hook

    try:
        for name, module in leaf_modules:
            hooks.append(module.register_forward_pre_hook(make_pre_hook(name)))
            hooks.append(module.register_forward_hook(make_post_hook(name)))

        for _ in range(int(repeat)):
            _raise_if_cancelled(should_cancel)
            with torch.no_grad():
                model(dummy)
            _raise_if_cancelled(should_cancel)
    finally:
        for hook in hooks:
            hook.remove()

    results: list[LayerStat] = []
    for name, module in leaf_modules:
        samples = timings.get(name, [])
        if not samples:
            continue
        results.append(
            LayerStat(
                name=name,
                type_name=type(module).__name__,
                params=_count_params(module),
                latency_ms=(sum(samples) / len(samples)) * 1000.0,
                output_shape=shapes.get(name, "N/A"),
            )
        )

    results.sort(key=lambda item: item.latency_ms, reverse=True)
    logger.info("[Profiler] 完成，共分析 %s 层", len(results))
    return results


class ProfilerThread(QThread):
    """在后台执行逐层分析并支持协作式取消。"""

    result_ready = Signal(list)
    log_msg = Signal(str)
    error = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        model_path: str,
        input_size: tuple[int, int, int, int],
        warmup: int,
        repeat: int,
        device_str: str,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.model_path = model_path
        self.input_size = input_size
        self.warmup = warmup
        self.repeat = repeat
        self.device_str = device_str

    def request_stop(self) -> None:
        self.requestInterruption()

    def run(self) -> None:
        try:
            self.log_msg.emit(f"开始分析: {Path(self.model_path).name}")
            self.log_msg.emit(f"输入尺寸: {self.input_size}  设备: {self.device_str}")
            stats = profile_model(
                model_path=self.model_path,
                input_size=self.input_size,
                warmup=self.warmup,
                repeat=self.repeat,
                device_str=self.device_str,
                should_cancel=self.isInterruptionRequested,
            )
            if self.isInterruptionRequested():
                raise ProfilingCancelledError("性能分析已取消")
            self.log_msg.emit(f"分析完成，共 {len(stats)} 层")
            self.result_ready.emit(stats)
        except ProfilingCancelledError:
            self.cancelled.emit()
        except Exception as exc:
            logger.error("[Profiler] 分析失败: %s", exc, exc_info=True)
            self.error.emit(str(exc))


__all__ = [
    "LayerStat",
    "ProfilerThread",
    "ProfilingCancelledError",
    "profile_model",
]
