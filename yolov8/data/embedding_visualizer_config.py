"""Validated configuration for dataset embedding visualization."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, ClassVar


_PREFIX = "data.embedding_visualizer"
_MISSING = object()


@lru_cache(maxsize=1)
def _project_config() -> Any:
    from yolov8.utils.config_manager import ConfigManager

    return ConfigManager()


def _source_value(source: Any, key: str) -> Any:
    if isinstance(source, Mapping):
        current: Any = source
        for part in key.split("."):
            if not isinstance(current, Mapping) or part not in current:
                return _MISSING
            current = current[part]
        return current
    getter = getattr(source, "get", None)
    if not callable(getter):
        return _MISSING
    try:
        return getter(key, _MISSING)
    except Exception:
        return _MISSING


def _read(config: Any, name: str) -> Any:
    key = f"{_PREFIX}.{name}"
    source = _project_config() if config is None else config
    value = _source_value(source, key)
    if value is _MISSING or value is None:
        raise ValueError(f"缺少语义嵌入配置: {key}")
    return value


def _integer(value: Any, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} 必须是大于等于 {minimum} 的整数")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是大于等于 {minimum} 的整数") from exc
    if not math.isfinite(numeric) or not numeric.is_integer() or numeric < minimum:
        raise ValueError(f"{name} 必须是大于等于 {minimum} 的整数")
    return int(numeric)


def _number(
    value: Any,
    name: str,
    minimum: float,
    maximum: float,
    *,
    minimum_inclusive: bool = True,
) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} 必须是有限数值")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是有限数值") from exc
    minimum_ok = numeric >= minimum if minimum_inclusive else numeric > minimum
    if not math.isfinite(numeric) or not minimum_ok or numeric > maximum:
        raise ValueError(f"{name} 超出允许范围")
    return numeric


def _boolean(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "yes", "1", "on"}:
            return True
        if normalized in {"false", "no", "0", "off"}:
            return False
    raise ValueError(f"{name} 必须是布尔值")


def _choice(value: Any, name: str, choices: frozenset[str]) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} 必须是字符串")
    normalized = value.strip().lower()
    if normalized not in choices:
        raise ValueError(f"{name} 必须是以下值之一: {', '.join(sorted(choices))}")
    return normalized


def _number_tuple(value: Any, name: str) -> tuple[float, float, float]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{name} 必须是包含 3 个数值的序列")
    normalized = tuple(_number(item, name, -float("inf"), float("inf")) for item in value)
    if len(normalized) != 3:
        raise ValueError(f"{name} 必须是包含 3 个数值的序列")
    return normalized


@dataclass(frozen=True)
class EmbeddingVisualizerSettings:
    """Configuration shared by feature extraction, reduction, and the GUI."""

    SUPPORTED_BACKENDS: ClassVar[frozenset[str]] = frozenset(
        {"auto", "hog", "torch"}
    )
    SUPPORTED_REDUCTION_METHODS: ClassVar[frozenset[str]] = frozenset(
        {"umap", "tsne", "pca"}
    )

    recursive: bool
    max_images: int
    backend: str
    hog_image_size: int
    hog_cell_size: int
    hog_block_size: int
    hog_block_stride: int
    hog_bins: int
    torch_model: str
    torch_device: str
    torch_batch_size: int
    torch_input_size: int
    torch_pretrained: bool
    torch_allow_weight_download: bool
    normalization_mean: tuple[float, float, float]
    normalization_std: tuple[float, float, float]
    reduction_method: str
    random_seed: int
    standardization_epsilon: float
    umap_n_neighbors: int
    umap_n_jobs: int
    umap_min_dist: float
    tsne_perplexity: float
    outlier_contamination: float
    outlier_neighbors: int
    distance_std_multiplier: float
    max_error_records: int
    ui_max_display_paths: int

    @classmethod
    def from_config(cls, config: Any = None) -> "EmbeddingVisualizerSettings":
        image_size = _integer(_read(config, "hog.image_size"), "hog.image_size")
        cell_size = _integer(_read(config, "hog.cell_size"), "hog.cell_size")
        block_size = _integer(_read(config, "hog.block_size"), "hog.block_size")
        block_stride = _integer(
            _read(config, "hog.block_stride"),
            "hog.block_stride",
        )
        if block_size > image_size:
            raise ValueError("hog.block_size 不能大于 hog.image_size")
        if block_size % cell_size:
            raise ValueError("hog.block_size 必须能被 hog.cell_size 整除")
        if (image_size - block_size) % block_stride:
            raise ValueError("HOG 图像尺寸、块尺寸与步长不兼容")

        normalization_std = _number_tuple(
            _read(config, "torch.normalization_std"),
            "torch.normalization_std",
        )
        if any(value <= 0.0 for value in normalization_std):
            raise ValueError("torch.normalization_std 必须全部大于 0")

        torch_model = _choice(
            _read(config, "torch.model"),
            "torch.model",
            frozenset({"resnet18"}),
        )
        torch_device_value = _read(config, "torch.device")
        if not isinstance(torch_device_value, str) or not torch_device_value.strip():
            raise ValueError("torch.device 必须是非空字符串")

        return cls(
            recursive=_boolean(_read(config, "recursive"), "recursive"),
            max_images=_integer(_read(config, "max_images"), "max_images"),
            backend=_choice(
                _read(config, "backend"),
                "backend",
                cls.SUPPORTED_BACKENDS,
            ),
            hog_image_size=image_size,
            hog_cell_size=cell_size,
            hog_block_size=block_size,
            hog_block_stride=block_stride,
            hog_bins=_integer(_read(config, "hog.bins"), "hog.bins"),
            torch_model=torch_model,
            torch_device=torch_device_value.strip(),
            torch_batch_size=_integer(
                _read(config, "torch.batch_size"),
                "torch.batch_size",
            ),
            torch_input_size=_integer(
                _read(config, "torch.input_size"),
                "torch.input_size",
            ),
            torch_pretrained=_boolean(
                _read(config, "torch.pretrained"),
                "torch.pretrained",
            ),
            torch_allow_weight_download=_boolean(
                _read(config, "torch.allow_weight_download"),
                "torch.allow_weight_download",
            ),
            normalization_mean=_number_tuple(
                _read(config, "torch.normalization_mean"),
                "torch.normalization_mean",
            ),
            normalization_std=normalization_std,
            reduction_method=_choice(
                _read(config, "reduction.method"),
                "reduction.method",
                cls.SUPPORTED_REDUCTION_METHODS,
            ),
            random_seed=_integer(
                _read(config, "reduction.random_seed"),
                "reduction.random_seed",
                0,
            ),
            standardization_epsilon=_number(
                _read(config, "reduction.standardization_epsilon"),
                "reduction.standardization_epsilon",
                0.0,
                float("inf"),
                minimum_inclusive=False,
            ),
            umap_n_neighbors=_integer(
                _read(config, "reduction.umap_n_neighbors"),
                "reduction.umap_n_neighbors",
                2,
            ),
            umap_n_jobs=_integer(
                _read(config, "reduction.umap_n_jobs"),
                "reduction.umap_n_jobs",
            ),
            umap_min_dist=_number(
                _read(config, "reduction.umap_min_dist"),
                "reduction.umap_min_dist",
                0.0,
                1.0,
            ),
            tsne_perplexity=_number(
                _read(config, "reduction.tsne_perplexity"),
                "reduction.tsne_perplexity",
                0.0,
                float("inf"),
                minimum_inclusive=False,
            ),
            outlier_contamination=_number(
                _read(config, "outlier.contamination"),
                "outlier.contamination",
                0.0,
                0.5,
                minimum_inclusive=False,
            ),
            outlier_neighbors=_integer(
                _read(config, "outlier.neighbors"),
                "outlier.neighbors",
                2,
            ),
            distance_std_multiplier=_number(
                _read(config, "outlier.distance_std_multiplier"),
                "outlier.distance_std_multiplier",
                0.0,
                float("inf"),
                minimum_inclusive=False,
            ),
            max_error_records=_integer(
                _read(config, "max_error_records"),
                "max_error_records",
            ),
            ui_max_display_paths=_integer(
                _read(config, "ui.max_display_paths"),
                "ui.max_display_paths",
            ),
        )


__all__ = ["EmbeddingVisualizerSettings"]
