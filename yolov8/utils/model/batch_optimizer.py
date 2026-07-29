#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Adaptive, lossless batch execution for inference workloads."""

from __future__ import annotations

import gc
import math
import time
from typing import Any, Callable, Optional, Sequence

import torch

from yolov8.utils.common.standardized_logger import get_logger
from yolov8.utils.model.batch_optimizer_config import BatchConfig


logger = get_logger(__name__)


class BatchOptimizer:
    """Tune and execute inference batches without dropping input items."""

    def __init__(
        self,
        device: Optional[torch.device] = None,
        config: Optional[BatchConfig] = None,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.device = (
            device
            if device is not None
            else torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        )
        self.config = config if config is not None else BatchConfig()
        self._clock = clock if clock is not None else time.perf_counter
        self.current_batch_size = self.config.initial_batch_size
        self.performance_history: list[float] = []
        self.memory_history: list[float] = []
        self.iteration_count = 0

    @property
    def _uses_cuda(self) -> bool:
        return (
            getattr(self.device, "type", str(self.device).split(":", 1)[0])
            == "cuda"
            and torch.cuda.is_available()
        )

    @staticmethod
    def _is_oom_error(exc: BaseException) -> bool:
        return "out of memory" in str(exc).lower()

    def _clear_cuda_cache(self) -> None:
        if self._uses_cuda:
            torch.cuda.empty_cache()
        gc.collect()

    def _synchronize_cuda(self) -> None:
        if self._uses_cuda:
            torch.cuda.synchronize(self.device)

    def _memory_usage_ratio(self) -> float:
        if not self._uses_cuda:
            return 0.0
        try:
            allocated = float(torch.cuda.memory_allocated(self.device))
            total = float(
                torch.cuda.get_device_properties(self.device).total_memory
            )
        except Exception as exc:
            logger.debug(
                "读取 CUDA 显存使用率失败: %s",
                exc,
                exc_info=True,
            )
            return 0.0
        return allocated / total if total > 0 else 0.0

    @staticmethod
    def _prepare_batch_input(sample_input: Any, batch_size: int) -> Any:
        if isinstance(sample_input, torch.Tensor):
            if sample_input.dim() == 0:
                return sample_input.repeat(batch_size)
            if sample_input.size(0) == 1:
                repeats = (batch_size,) + (1,) * (
                    sample_input.dim() - 1
                )
                return sample_input.repeat(repeats)
            expanded = sample_input.unsqueeze(0)
            repeats = (batch_size,) + (1,) * sample_input.dim()
            return expanded.repeat(repeats)
        return [sample_input] * batch_size

    @staticmethod
    def _invoke_model(model: Any, batch_input: Any) -> Any:
        predict = getattr(model, "predict", None)
        if callable(predict):
            return predict(batch_input)
        if callable(model):
            return model(batch_input)
        raise TypeError("model 必须可调用或提供 predict()")

    def get_optimal_batch_size(
        self,
        model: Any,
        sample_input: Any,
        max_iterations: int | None = None,
    ) -> int:
        """Benchmark geometric batch candidates and return the best size."""
        limit = (
            self.config.search_max_iterations
            if max_iterations is None
            else max_iterations
        )
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("max_iterations 必须是正整数")

        logger.info("开始自动调整批量大小...")
        best_batch_size = self.config.min_batch_size
        best_throughput = 0.0
        test_batch_size = self.config.min_batch_size
        self.iteration_count = 0

        while (
            test_batch_size <= self.config.max_batch_size
            and self.iteration_count < limit
        ):
            self.iteration_count += 1
            try:
                self._clear_cuda_cache()
                throughput = self._test_batch_size(
                    model,
                    sample_input,
                    test_batch_size,
                )
            except RuntimeError as exc:
                if not self._is_oom_error(exc):
                    raise
                logger.warning(
                    "批量大小 %s 超出内存限制",
                    test_batch_size,
                )
                self._clear_cuda_cache()
                break

            if throughput > best_throughput:
                best_throughput = throughput
                best_batch_size = test_batch_size
            memory_used = self._memory_usage_ratio()
            if memory_used > self.config.memory_threshold:
                logger.warning(
                    "批量大小 %s 内存使用过高 (%.2f%%)，停止测试",
                    test_batch_size,
                    memory_used * 100,
                )
                break
            if test_batch_size == self.config.max_batch_size:
                break
            test_batch_size = min(
                max(test_batch_size + 1, test_batch_size * 2),
                self.config.max_batch_size,
            )

        self.current_batch_size = best_batch_size
        logger.info(
            "最优批量大小: %s, 吞吐量: %.2f samples/s",
            best_batch_size,
            best_throughput,
        )
        return best_batch_size

    def _test_batch_size(
        self,
        model: Any,
        sample_input: Any,
        batch_size: int,
    ) -> float:
        batch_input = self._prepare_batch_input(
            sample_input,
            batch_size,
        )
        with torch.inference_mode():
            for _ in range(self.config.warmup_iterations):
                try:
                    self._invoke_model(model, batch_input)
                except Exception as exc:
                    logger.debug(
                        "预热过程中发生错误: %s",
                        exc,
                    )
                    break

            self._synchronize_cuda()
            start_time = self._clock()
            for _ in range(self.config.benchmark_iterations):
                try:
                    self._invoke_model(model, batch_input)
                except Exception as exc:
                    logger.error(
                        "测试批量大小 %s 时出错: %s",
                        batch_size,
                        exc,
                    )
                    return 0.0
            self._synchronize_cuda()

        elapsed_time = self._clock() - start_time
        if elapsed_time <= 0 or not math.isfinite(elapsed_time):
            return 0.0
        return (
            batch_size
            * self.config.benchmark_iterations
            / elapsed_time
        )

    @staticmethod
    def _validated_metric(
        value: Any,
        name: str,
        *,
        maximum: float | None = None,
    ) -> float:
        if isinstance(value, bool):
            raise ValueError(f"{name} 必须是有限非负数")
        try:
            normalized = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} 必须是有限非负数") from exc
        if (
            not math.isfinite(normalized)
            or normalized < 0
            or (maximum is not None and normalized > maximum)
        ):
            raise ValueError(f"{name} 超出有效范围")
        return normalized

    def _append_history(
        self,
        memory_usage: float,
        throughput: float,
    ) -> None:
        self.memory_history.append(memory_usage)
        self.performance_history.append(throughput)
        overflow = len(self.memory_history) - self.config.history_size
        if overflow > 0:
            del self.memory_history[:overflow]
            del self.performance_history[:overflow]

    def adjust_batch_size_dynamically(
        self,
        current_memory_usage: float,
        current_throughput: float,
    ) -> int:
        """Adjust the current size from validated memory and throughput."""
        if not self.config.auto_adjust:
            return self.current_batch_size
        memory_usage = self._validated_metric(
            current_memory_usage,
            "current_memory_usage",
            maximum=1,
        )
        throughput = self._validated_metric(
            current_throughput,
            "current_throughput",
        )
        self._append_history(memory_usage, throughput)

        if memory_usage > self.config.memory_threshold:
            candidate = math.floor(
                self.current_batch_size * self.config.shrink_factor
            )
            new_batch_size = max(
                min(self.current_batch_size - 1, candidate),
                self.config.min_batch_size,
            )
            if new_batch_size < self.current_batch_size:
                logger.info(
                    "内存使用过高 (%.2f%%)，减小批量大小: %s -> %s",
                    memory_usage * 100,
                    self.current_batch_size,
                    new_batch_size,
                )
                self.current_batch_size = new_batch_size
            return self.current_batch_size

        low_memory_threshold = self.config.memory_threshold * 0.7
        window = self.config.stability_window
        if (
            memory_usage < low_memory_threshold
            and len(self.performance_history) >= window
            and self.current_batch_size < self.config.max_batch_size
        ):
            recent = self.performance_history[-window:]
            reference = recent[0]
            stable = reference > 0 and all(
                abs(value - reference) / reference
                <= self.config.throughput_tolerance
                for value in recent
            )
            if stable:
                candidate = math.ceil(
                    self.current_batch_size
                    * self.config.growth_factor
                )
                new_batch_size = min(
                    max(self.current_batch_size + 1, candidate),
                    self.config.max_batch_size,
                )
                logger.info(
                    "内存充足且性能稳定，增加批量大小: %s -> %s",
                    self.current_batch_size,
                    new_batch_size,
                )
                self.current_batch_size = new_batch_size
        return self.current_batch_size

    @staticmethod
    def _normalized_results(batch_results: Any) -> list[Any]:
        if isinstance(batch_results, list):
            return batch_results
        if isinstance(batch_results, tuple):
            return list(batch_results)
        return [batch_results]

    def optimize_batch_processing(
        self,
        items: Sequence[Any],
        process_func: Callable[[list[Any]], Any],
        batch_size: Optional[int] = None,
    ) -> list[Any]:
        """Process every input exactly once, retrying OOM batches smaller."""
        if not callable(process_func):
            raise TypeError("process_func 必须可调用")
        active_batch_size = (
            self.current_batch_size
            if batch_size is None
            else batch_size
        )
        if (
            isinstance(active_batch_size, bool)
            or not isinstance(active_batch_size, int)
            or active_batch_size <= 0
        ):
            raise ValueError("batch_size 必须是正整数")
        active_batch_size = min(
            max(active_batch_size, self.config.min_batch_size),
            self.config.max_batch_size,
        )

        results: list[Any] = []
        index = 0
        total_items = len(items)
        logger.info(
            "开始批量处理 %s 个项目，批量大小: %s",
            total_items,
            active_batch_size,
        )
        while index < total_items:
            current_size = min(
                active_batch_size,
                total_items - index,
            )
            batch = list(items[index : index + current_size])
            started_at = self._clock()
            try:
                batch_results = process_func(batch)
            except RuntimeError as exc:
                if not self._is_oom_error(exc):
                    raise
                if active_batch_size <= self.config.min_batch_size:
                    self._clear_cuda_cache()
                    raise RuntimeError(
                        "最小批量仍发生显存不足，无法继续处理"
                    ) from exc
                candidate = math.floor(
                    active_batch_size
                    * self.config.oom_shrink_factor
                )
                active_batch_size = max(
                    min(active_batch_size - 1, candidate),
                    self.config.min_batch_size,
                )
                self.current_batch_size = active_batch_size
                self._clear_cuda_cache()
                logger.warning(
                    "批量处理显存不足，将批量大小降至 %s 并重试",
                    active_batch_size,
                )
                continue

            results.extend(self._normalized_results(batch_results))
            elapsed = self._clock() - started_at
            index += current_size
            if self.config.auto_adjust and self._uses_cuda:
                throughput = (
                    current_size / elapsed
                    if elapsed > 0 and math.isfinite(elapsed)
                    else 0.0
                )
                active_batch_size = self.adjust_batch_size_dynamically(
                    self._memory_usage_ratio(),
                    throughput,
                )

        logger.info(
            "批量处理完成，共产生 %s 个结果",
            len(results),
        )
        return results

    def get_memory_stats(self) -> dict[str, float]:
        """Return CUDA memory counters in GiB and total-memory ratio."""
        if not self._uses_cuda:
            return {}
        try:
            allocated = float(torch.cuda.memory_allocated(self.device))
            reserved = float(torch.cuda.memory_reserved(self.device))
            max_allocated = float(
                torch.cuda.max_memory_allocated(self.device)
            )
            total = float(
                torch.cuda.get_device_properties(self.device).total_memory
            )
        except Exception as exc:
            logger.warning(
                "读取 CUDA 显存统计失败: %s",
                exc,
            )
            return {}
        gib = float(1024**3)
        return {
            "allocated": allocated / gib,
            "reserved": reserved / gib,
            "max_allocated": max_allocated / gib,
            "total": total / gib,
            "usage_ratio": allocated / total if total > 0 else 0.0,
        }

    def reset(self) -> None:
        """Reset tuning state and release cached accelerator memory."""
        self.current_batch_size = self.config.initial_batch_size
        self.performance_history.clear()
        self.memory_history.clear()
        self.iteration_count = 0
        self._clear_cuda_cache()


__all__ = ["BatchConfig", "BatchOptimizer"]
