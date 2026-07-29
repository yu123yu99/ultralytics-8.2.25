"""Batch-size search and configuration persistence for the automatic tuner."""

from __future__ import annotations

import os
import stat
import tempfile
from dataclasses import dataclass
import logging
import math
from pathlib import Path
from typing import Any, Mapping

import torch
import yaml

from yolov8.utils.common.filesystem_retry import (
    FilesystemRetrySettings,
    load_filesystem_retry_settings,
    retry_filesystem_access_error,
)


_CONFIG_PREFIX = "optimization.auto_tuner"
logger = logging.getLogger(__name__)


def _required(config: Any, name: str) -> Any:
    key = f"{_CONFIG_PREFIX}.{name}"
    value = config.get(key, None)
    if value is None:
        raise ValueError(f"缺少自动调参配置: {key}")
    return value


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} 必须是正整数")
    try:
        normalized = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是正整数") from exc
    if normalized <= 0 or normalized != value:
        raise ValueError(f"{name} 必须是正整数")
    return normalized


def _nonnegative_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} 必须是非负整数")
    try:
        normalized = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是非负整数") from exc
    if normalized < 0 or normalized != value:
        raise ValueError(f"{name} 必须是非负整数")
    return normalized


def _finite_float(
    value: Any,
    name: str,
    *,
    minimum: float = 0.0,
    inclusive: bool = True,
) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} 必须是有限数值")
    try:
        normalized = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是有限数值") from exc
    below_minimum = normalized < minimum if inclusive else normalized <= minimum
    if not math.isfinite(normalized) or below_minimum:
        comparator = "不小于" if inclusive else "大于"
        raise ValueError(f"{name} 必须是{comparator} {minimum} 的有限数值")
    return normalized


def _nonempty_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} 必须是非空字符串")
    return value.strip()


def _string_choices(value: Any, name: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ValueError(f"{name} 必须是非空字符串列表")
    choices = tuple(
        dict.fromkeys(_nonempty_string(item, name).lower() for item in value)
    )
    if not choices:
        raise ValueError(f"{name} 必须是非空字符串列表")
    return choices


@dataclass(frozen=True)
class BatchSizeSearchSettings:
    """Validated limits for exact-batch inference probing."""

    start_batch: int
    max_batch: int

    @classmethod
    def from_config(cls, config: Any) -> "BatchSizeSearchSettings":
        start_batch = _positive_int(
            _required(config, "batch_search.start_batch"),
            "batch_search.start_batch",
        )
        max_batch = _positive_int(
            _required(config, "batch_search.max_batch"),
            "batch_search.max_batch",
        )
        if start_batch > max_batch:
            raise ValueError("batch_search.start_batch 不能大于 batch_search.max_batch")
        return cls(start_batch=start_batch, max_batch=max_batch)


@dataclass(frozen=True)
class OptimalConfigSettings:
    """Validated defaults for generated hardware recommendations."""

    output_path: Path
    model_size: str
    task: str
    supported_model_sizes: tuple[str, ...]
    supported_tasks: tuple[str, ...]
    print_summary: bool

    @classmethod
    def from_config(cls, config: Any) -> "OptimalConfigSettings":
        supported_model_sizes = _string_choices(
            _required(config, "config_generation.supported_model_sizes"),
            "config_generation.supported_model_sizes",
        )
        supported_tasks = _string_choices(
            _required(config, "config_generation.supported_tasks"),
            "config_generation.supported_tasks",
        )
        model_size = _nonempty_string(
            _required(config, "config_generation.model_size"),
            "config_generation.model_size",
        ).lower()
        task = _nonempty_string(
            _required(config, "config_generation.task"),
            "config_generation.task",
        ).lower()
        print_summary = _required(config, "config_generation.print_summary")
        if not isinstance(print_summary, bool):
            raise ValueError("config_generation.print_summary 必须是布尔值")
        if model_size not in supported_model_sizes:
            raise ValueError(
                f"config_generation.model_size 不受支持: {model_size}"
            )
        if task not in supported_tasks:
            raise ValueError(f"config_generation.task 不受支持: {task}")
        return cls(
            output_path=Path(
                _nonempty_string(
                    _required(config, "config_generation.output_path"),
                    "config_generation.output_path",
                )
            ),
            model_size=model_size,
            task=task,
            supported_model_sizes=supported_model_sizes,
            supported_tasks=supported_tasks,
            print_summary=print_summary,
        )

    def resolve_model_size(self, model_size: str | None) -> str:
        resolved = (
            self.model_size
            if model_size is None
            else _nonempty_string(model_size, "model_size").lower()
        )
        if resolved not in self.supported_model_sizes:
            raise ValueError(f"不支持的模型规格: {resolved}")
        return resolved

    def resolve_task(self, task: str | None) -> str:
        resolved = (
            self.task if task is None else _nonempty_string(task, "task").lower()
        )
        if resolved not in self.supported_tasks:
            raise ValueError(f"不支持的自动配置任务: {resolved}")
        return resolved


@dataclass(frozen=True)
class GpuMemoryBatchTier:
    minimum_gb: float
    batch_size: int


@dataclass(frozen=True)
class HardwareRecommendationSettings:
    """Configuration-driven hardware recommendation policy."""

    primary_gpu_index: int
    cpu_fallback_batch: int
    default_gpu_batch: int
    model_size_multipliers: Mapping[str, float]
    gpu_memory_batch_tiers: tuple[GpuMemoryBatchTier, ...]
    windows_max_workers: int
    windows_core_divisor: int
    other_max_workers: int
    fp16_min_compute_capability: float
    cpu_backend: str
    gpu_backend: str
    gpu_fallback_backend: str
    backend_modules: Mapping[str, str]

    @classmethod
    def from_config(cls, config: Any) -> "HardwareRecommendationSettings":
        prefix = "hardware_recommendation"
        supported_backends = frozenset(
            {"pytorch", "onnx", "openvino", "tensorrt"}
        )

        raw_multipliers = _required(config, f"{prefix}.model_size_multipliers")
        if not isinstance(raw_multipliers, Mapping) or not raw_multipliers:
            raise ValueError(
                "hardware_recommendation.model_size_multipliers 必须是非空映射"
            )
        multipliers = {
            _nonempty_string(key, "model_size_multipliers key").lower(): _finite_float(
                value,
                f"model_size_multipliers.{key}",
                minimum=0.0,
                inclusive=False,
            )
            for key, value in raw_multipliers.items()
        }
        supported_sizes = _string_choices(
            _required(config, "config_generation.supported_model_sizes"),
            "config_generation.supported_model_sizes",
        )
        missing_sizes = sorted(set(supported_sizes) - set(multipliers))
        if missing_sizes:
            raise ValueError(
                "model_size_multipliers 缺少模型规格: " + ", ".join(missing_sizes)
            )

        raw_tiers = _required(config, f"{prefix}.gpu_memory_batch_tiers")
        if isinstance(raw_tiers, (str, bytes)) or not isinstance(
            raw_tiers,
            (list, tuple),
        ):
            raise ValueError(
                "hardware_recommendation.gpu_memory_batch_tiers 必须是非空列表"
            )
        tiers = []
        for index, raw_tier in enumerate(raw_tiers):
            if not isinstance(raw_tier, Mapping):
                raise ValueError(f"gpu_memory_batch_tiers[{index}] 必须是映射")
            tiers.append(
                GpuMemoryBatchTier(
                    minimum_gb=_finite_float(
                        raw_tier.get("minimum_gb"),
                        f"gpu_memory_batch_tiers[{index}].minimum_gb",
                    ),
                    batch_size=_positive_int(
                        raw_tier.get("batch_size"),
                        f"gpu_memory_batch_tiers[{index}].batch_size",
                    ),
                )
            )
        if not tiers:
            raise ValueError(
                "hardware_recommendation.gpu_memory_batch_tiers 必须是非空列表"
            )
        minimums = [tier.minimum_gb for tier in tiers]
        if len(minimums) != len(set(minimums)):
            raise ValueError("gpu_memory_batch_tiers.minimum_gb 不能重复")
        tiers.sort(key=lambda tier: tier.minimum_gb, reverse=True)

        def backend(name: str) -> str:
            normalized = _nonempty_string(
                _required(config, f"{prefix}.backends.{name}"),
                f"hardware_recommendation.backends.{name}",
            ).lower()
            if normalized not in supported_backends:
                raise ValueError(f"不支持的硬件推荐后端: {normalized}")
            return normalized

        cpu_backend = backend("cpu")
        gpu_backend = backend("gpu")
        gpu_fallback_backend = backend("gpu_fallback")
        raw_modules = _required(config, f"{prefix}.backends.module_names")
        if not isinstance(raw_modules, Mapping):
            raise ValueError(
                "hardware_recommendation.backends.module_names 必须是映射"
            )
        backend_modules = {
            _nonempty_string(key, "backend module key").lower(): _nonempty_string(
                value,
                f"backend module {key}",
            )
            for key, value in raw_modules.items()
        }
        for selected_backend in (
            cpu_backend,
            gpu_backend,
            gpu_fallback_backend,
        ):
            if (
                selected_backend != "pytorch"
                and selected_backend not in backend_modules
            ):
                raise ValueError(
                    f"后端 {selected_backend} 缺少依赖模块名配置"
                )

        return cls(
            primary_gpu_index=_nonnegative_int(
                _required(config, f"{prefix}.primary_gpu_index"),
                "hardware_recommendation.primary_gpu_index",
            ),
            cpu_fallback_batch=_positive_int(
                _required(config, f"{prefix}.cpu_fallback_batch"),
                "hardware_recommendation.cpu_fallback_batch",
            ),
            default_gpu_batch=_positive_int(
                _required(config, f"{prefix}.default_gpu_batch"),
                "hardware_recommendation.default_gpu_batch",
            ),
            model_size_multipliers=multipliers,
            gpu_memory_batch_tiers=tuple(tiers),
            windows_max_workers=_positive_int(
                _required(config, f"{prefix}.workers.windows_max"),
                "hardware_recommendation.workers.windows_max",
            ),
            windows_core_divisor=_positive_int(
                _required(config, f"{prefix}.workers.windows_core_divisor"),
                "hardware_recommendation.workers.windows_core_divisor",
            ),
            other_max_workers=_positive_int(
                _required(config, f"{prefix}.workers.other_max"),
                "hardware_recommendation.workers.other_max",
            ),
            fp16_min_compute_capability=_finite_float(
                _required(
                    config,
                    f"{prefix}.precision.fp16_min_compute_capability",
                ),
                "hardware_recommendation.precision.fp16_min_compute_capability",
            ),
            cpu_backend=cpu_backend,
            gpu_backend=gpu_backend,
            gpu_fallback_backend=gpu_fallback_backend,
            backend_modules=backend_modules,
        )

    def batch_multiplier(self, model_size: str) -> float:
        normalized = _nonempty_string(model_size, "model_size").lower()
        if normalized not in self.model_size_multipliers:
            raise ValueError(f"不支持的模型规格: {normalized}")
        return self.model_size_multipliers[normalized]


def _model_device(model: torch.nn.Module, sample_input: torch.Tensor) -> torch.device:
    parameter = next(model.parameters(), None)
    if parameter is not None:
        return parameter.device
    buffer = next(model.buffers(), None)
    if buffer is not None:
        return buffer.device
    return sample_input.device


def _is_out_of_memory(error: RuntimeError) -> bool:
    cuda_oom = getattr(torch.cuda, "OutOfMemoryError", None)
    if cuda_oom is not None and isinstance(error, cuda_oom):
        return True
    message = str(error).lower()
    return any(
        marker in message
        for marker in (
            "out of memory",
            "not enough memory",
            "can't allocate memory",
            "cannot allocate memory",
        )
    )


def _release_cuda_cache(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


class BatchSizeSearcher:
    """Find the largest runnable batch while preserving the model's state."""

    def __init__(self, settings: BatchSizeSearchSettings) -> None:
        self.settings = settings

    @staticmethod
    def _resolve_limits(
        settings: BatchSizeSearchSettings,
        start_batch: int | None,
        max_batch: int | None,
    ) -> tuple[int, int]:
        start = (
            settings.start_batch
            if start_batch is None
            else _positive_int(start_batch, "start_batch")
        )
        maximum = (
            settings.max_batch
            if max_batch is None
            else _positive_int(max_batch, "max_batch")
        )
        if start > maximum:
            raise ValueError("start_batch 不能大于 max_batch")
        return start, maximum

    @staticmethod
    def _can_run(
        model: torch.nn.Module,
        base_sample: torch.Tensor,
        batch_size: int,
        device: torch.device,
    ) -> bool:
        batch = None
        output = None
        try:
            repeats = (batch_size,) + (1,) * (base_sample.ndim - 1)
            batch = base_sample.repeat(repeats)
            with torch.inference_mode():
                output = model(batch)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            return True
        except RuntimeError as exc:
            if _is_out_of_memory(exc):
                return False
            raise
        finally:
            del output
            del batch
            _release_cuda_cache(device)

    def find(
        self,
        model: torch.nn.Module,
        sample_input: torch.Tensor,
        *,
        start_batch: int | None = None,
        max_batch: int | None = None,
    ) -> int:
        if not isinstance(model, torch.nn.Module):
            raise TypeError("model 必须是 torch.nn.Module")
        if not isinstance(sample_input, torch.Tensor):
            raise TypeError("sample_input 必须是 torch.Tensor")
        if sample_input.ndim < 1 or sample_input.shape[0] < 1:
            raise ValueError("sample_input 必须包含非空的首维批次")

        start, maximum = self._resolve_limits(
            self.settings,
            start_batch,
            max_batch,
        )
        device = _model_device(model, sample_input)
        was_training = model.training
        base_sample = None
        try:
            model.eval()
            base_sample = sample_input[:1].detach().to(device)
            left, right = start, maximum
            optimal = 0
            while left <= right:
                candidate = (left + right) // 2
                if self._can_run(model, base_sample, candidate, device):
                    optimal = candidate
                    left = candidate + 1
                else:
                    right = candidate - 1
        finally:
            model.train(was_training)
            del base_sample
            _release_cuda_cache(device)

        if optimal == 0:
            raise RuntimeError(f"起始 batch_size={start} 无法在当前设备上运行")
        return optimal


def write_yaml_atomic(
    config: Mapping[str, Any],
    output_path: str | Path,
    *,
    filesystem_retry_settings: FilesystemRetrySettings | None = None,
) -> Path:
    """Serialize a mapping and atomically replace the destination YAML file."""

    if not isinstance(config, Mapping):
        raise TypeError("自动配置结果必须是映射")
    target = Path(output_path).expanduser().resolve()
    if target.exists() and target.is_dir():
        raise IsADirectoryError(f"自动配置输出路径是目录: {target}")
    retry_settings = (
        filesystem_retry_settings
        if filesystem_retry_settings is not None
        else load_filesystem_retry_settings()
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = yaml.safe_dump(
        dict(config),
        default_flow_style=False,
        sort_keys=False,
        allow_unicode=True,
    )

    descriptor, temporary_name = tempfile.mkstemp(
        dir=target.parent,
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if target.exists():
            retry_filesystem_access_error(
                lambda: os.chmod(temporary, stat.S_IMODE(target.stat().st_mode)),
                retry_settings,
            )
        retry_filesystem_access_error(
            lambda: os.replace(temporary, target),
            retry_settings,
        )
    except Exception:
        raise
    finally:
        if temporary.exists():
            try:
                retry_filesystem_access_error(
                    lambda: temporary.unlink(missing_ok=True),
                    retry_settings,
                )
            except OSError:
                logger.warning(
                    "Failed to remove auto-tuner temporary config %s",
                    temporary,
                    exc_info=True,
                )
    return target


__all__ = [
    "BatchSizeSearcher",
    "BatchSizeSearchSettings",
    "GpuMemoryBatchTier",
    "HardwareRecommendationSettings",
    "OptimalConfigSettings",
    "write_yaml_atomic",
]
