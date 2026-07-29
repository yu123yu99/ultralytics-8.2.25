"""Verified structural-pruning facade for Ultralytics checkpoints."""

from __future__ import annotations

import copy
import logging
import time
from pathlib import Path
from typing import Any, Optional

import torch
from torch import nn

from yolov8.optimization.base import BaseOptimizer, load_yolo_model
from yolov8.optimization.pruning_artifact import (
    PrunedCheckpointArtifact,
    save_pruned_checkpoint_atomically,
)
from yolov8.optimization.pruning_config import (
    StructuralPruningConfig,
    load_structural_pruning_config,
)
from yolov8.optimization.pruning_quality import (
    PruningQualityMetrics,
    evaluate_pruning_quality,
)
from yolov8.optimization.structural_pruning import (
    StructuralPruningMetrics,
    prune_structural_channels,
)
from yolov8.utils.common.env_config import get_config_manager
from yolov8.utils.common.filesystem_retry import load_filesystem_retry_settings


class ModelPruner(BaseOptimizer):
    """Physically remove coupled channels and publish a verified checkpoint."""

    def __init__(
        self,
        model_path: str,
        logger: Optional[logging.Logger] = None,
        config_manager: Optional[Any] = None,
        yolo_class: Optional[Any] = None,
        model_instance: Optional[Any] = None,
    ) -> None:
        source = Path(model_path).expanduser()
        if not source.is_file():
            raise FileNotFoundError(f"模型文件不存在: {source}")
        if source.stat().st_size <= 0:
            raise ValueError(f"模型文件为空: {source}")

        config = (
            config_manager
            if config_manager is not None
            else get_config_manager()
        )
        super().__init__(str(source.resolve()), logger, config)
        self._filesystem_retry_settings = load_filesystem_retry_settings(config)
        self.runtime_config = load_structural_pruning_config(config)
        self._yolo_class = yolo_class
        self.model = (
            model_instance
            if model_instance is not None
            else load_yolo_model(
                self.model_path,
                logger=self.logger,
                yolo_class=yolo_class,
            )
        )
        self._total_prunings = 0
        self._last_metrics: StructuralPruningMetrics | None = None
        self._last_artifact: PrunedCheckpointArtifact | None = None
        self._last_quality: PruningQualityMetrics | None = None

    def _persistence_retry_settings(self):
        settings = getattr(self, "_filesystem_retry_settings", None)
        if settings is None:
            settings = load_filesystem_retry_settings(getattr(self, "config", None))
            self._filesystem_retry_settings = settings
        return settings

    @property
    def last_metrics(self) -> StructuralPruningMetrics | None:
        """Return metrics from the last successful physical pruning."""
        return self._last_metrics

    @property
    def last_artifact(self) -> PrunedCheckpointArtifact | None:
        """Return metadata from the last successfully published checkpoint."""
        return self._last_artifact

    @property
    def last_quality(self) -> PruningQualityMetrics | None:
        """Return dataset-backed quality metrics from the last operation."""
        return self._last_quality

    def optimize(
        self,
        pruning_ratio: Optional[float] = None,
        prune_type: Optional[str] = None,
        **kwargs: Any,
    ) -> str:
        """Run the configured structural-pruning operation."""
        ratio = (
            self.runtime_config.default_ratio
            if pruning_ratio is None
            else pruning_ratio
        )
        normalized_type = "structured" if prune_type is None else prune_type
        return self.prune_model(
            pruning_ratio=ratio,
            prune_type=normalized_type,
            **kwargs,
        )

    @staticmethod
    def _default_output_path(source_path: str | Path) -> Path:
        source = Path(source_path)
        return source.with_name(f"{source.stem}_pruned_structured.pt")

    def _loader_factory(self) -> Any:
        return self._yolo_class

    def _working_copy(self) -> Any:
        try:
            return copy.deepcopy(self.model)
        except Exception:
            self.logger.warning(
                "无法复制模型实例，将从源检查点重新加载",
                exc_info=True,
            )
            return load_yolo_model(
                self.model_path,
                logger=self.logger,
                yolo_class=self._yolo_class,
            )

    def prune_model(
        self,
        pruning_ratio: Optional[float] = None,
        prune_type: str = "structured",
        pruning_method: str = "l1",
        save_path: Optional[str] = None,
        fine_tune: bool = False,
        fine_tune_epochs: int = 5,
        data_config: str | Path | None = None,
    ) -> str:
        """Physically prune channels, atomically save, reload, and verify."""
        if str(prune_type).strip().lower() != "structured":
            raise ValueError(
                "非结构化掩码不会减小标准 .pt 模型，压缩产物仅支持 structured"
            )
        if fine_tune:
            raise ValueError(
                "剪枝后微调必须通过独立训练流程执行，不能在产物保存阶段隐式运行"
            )
        if isinstance(fine_tune_epochs, bool) or not isinstance(
            fine_tune_epochs,
            int,
        ):
            raise ValueError("fine_tune_epochs must be an integer")
        if fine_tune_epochs <= 0:
            raise ValueError("fine_tune_epochs must be positive")

        ratio = self.runtime_config.validate_ratio(
            self.runtime_config.default_ratio
            if pruning_ratio is None
            else pruning_ratio
        )
        method = str(pruning_method).strip().lower()
        destination = (
            self._default_output_path(self.model_path)
            if save_path is None
            else Path(save_path).expanduser()
        )
        working_wrapper = self._working_copy()
        working_module = getattr(working_wrapper, "model", None)
        if not isinstance(working_module, nn.Module):
            raise RuntimeError("YOLO 包装器未包含可剪枝的 PyTorch 模型")

        self.logger.info(
            "开始真实结构化通道剪枝: ratio=%.2f method=%s",
            ratio,
            method,
        )
        started_at = time.monotonic()
        metrics = prune_structural_channels(
            working_module,
            ratio,
            method,
            self.runtime_config,
        )
        quality_holder: dict[str, PruningQualityMetrics] = {}

        def validate_quality(temporary_path: Path) -> None:
            if data_config is None:
                return
            quality_holder["metrics"] = evaluate_pruning_quality(
                self.model_path,
                temporary_path,
                data_config,
                self.runtime_config,
                loader_factory=self._loader_factory(),
            )

        artifact = save_pruned_checkpoint_atomically(
            working_wrapper,
            destination,
            self.model_path,
            original_parameters=metrics.original_parameters,
            expected_pruned_parameters=metrics.pruned_parameters,
            image_size=self.runtime_config.image_size,
            minimum_file_reduction=(
                self.runtime_config.minimum_file_reduction
            ),
            loader_factory=self._loader_factory(),
            additional_validator=validate_quality,
            filesystem_retry_settings=self._persistence_retry_settings(),
        )

        elapsed = time.monotonic() - started_at
        self.model = working_wrapper
        self._last_metrics = metrics
        self._last_artifact = artifact
        self._last_quality = quality_holder.get("metrics")
        self._total_prunings += 1
        self._total_operations += 1
        self._total_operation_time += elapsed
        self.logger.info(
            "结构化剪枝完成: params %.2f%%, MACs %.2f%%, file %.2f%%, path=%s",
            metrics.parameter_reduction_ratio * 100.0,
            metrics.macs_reduction_ratio * 100.0,
            artifact.file_reduction_ratio * 100.0,
            artifact.path,
        )
        return str(artifact.path)

    def pruning_pipeline(
        self,
        pruning_ratio: Optional[float] = None,
        pruning_type: str = "structured",
        output_path: Optional[str] = None,
        pruning_method: str = "l1",
        data_config: str | Path | None = None,
    ) -> dict[str, Any]:
        """Run structural pruning and return measured, validated reductions."""
        pruned_path = self.prune_model(
            pruning_ratio=pruning_ratio,
            prune_type=pruning_type,
            pruning_method=pruning_method,
            save_path=output_path,
            data_config=data_config,
        )
        metrics = self._last_metrics
        artifact = self._last_artifact
        if metrics is None or artifact is None:
            raise RuntimeError("剪枝完成但缺少验证指标")

        original_size_mb = artifact.original_bytes / (1024 * 1024)
        pruned_size_mb = artifact.pruned_bytes / (1024 * 1024)
        quality = self._last_quality
        return {
            "original_size_mb": original_size_mb,
            "pruned_size_mb": pruned_size_mb,
            "compression_ratio": artifact.file_reduction_ratio * 100.0,
            "file_reduction_ratio": artifact.file_reduction_ratio,
            "original_parameters": metrics.original_parameters,
            "pruned_parameters": metrics.pruned_parameters,
            "parameter_reduction_ratio": metrics.parameter_reduction_ratio,
            "original_macs": metrics.original_macs,
            "pruned_macs": metrics.pruned_macs,
            "macs_reduction_ratio": metrics.macs_reduction_ratio,
            "dependency_groups": metrics.dependency_groups,
            "replaced_c2f_modules": metrics.replaced_c2f_modules,
            "pruned_model_path": pruned_path,
            "pruning_ratio": (
                self.runtime_config.default_ratio
                if pruning_ratio is None
                else float(pruning_ratio)
            ),
            "pruning_type": "structured",
            "pruning_method": str(pruning_method).strip().lower(),
            "verified": True,
            "quality_verified": quality is not None,
            "baseline_map50": (
                quality.baseline_map50 if quality is not None else None
            ),
            "pruned_map50": (
                quality.pruned_map50 if quality is not None else None
            ),
            "map50_retention": (
                quality.map50_retention if quality is not None else None
            ),
            "map50_drop": (
                quality.map50_drop if quality is not None else None
            ),
        }

    def get_statistics(self) -> dict[str, Any]:
        """Return cumulative and last-operation pruning statistics."""
        stats = super().get_statistics()
        stats["total_prunings"] = self._total_prunings
        if self._last_metrics is not None:
            stats["last_parameter_reduction_ratio"] = (
                self._last_metrics.parameter_reduction_ratio
            )
            stats["last_macs_reduction_ratio"] = (
                self._last_metrics.macs_reduction_ratio
            )
        if self._last_artifact is not None:
            stats["last_file_reduction_ratio"] = (
                self._last_artifact.file_reduction_ratio
            )
            stats["last_output_path"] = str(self._last_artifact.path)
        if self._last_quality is not None:
            stats["last_baseline_map50"] = self._last_quality.baseline_map50
            stats["last_pruned_map50"] = self._last_quality.pruned_map50
            stats["last_map50_retention"] = self._last_quality.map50_retention
        return stats


class ChannelPruner:
    """Compatibility adapter for callers that own a raw PyTorch module."""

    def __init__(
        self,
        model: nn.Module,
        config: StructuralPruningConfig,
    ) -> None:
        if not isinstance(model, nn.Module):
            raise TypeError("model must be a torch.nn.Module")
        self.model = model
        self.config = config
        self.last_metrics: StructuralPruningMetrics | None = None

    def get_layer_scores(self, layer: nn.Module) -> torch.Tensor | None:
        """Return L1 output-channel scores without mutating dependencies."""
        if not isinstance(layer, nn.Conv2d):
            return None
        return torch.norm(layer.weight.detach(), p=1, dim=(1, 2, 3))

    def prune_layer(self, _layer: nn.Module, _amount: float = 0.3) -> None:
        """Reject unsafe single-layer pruning that would break graph coupling."""
        raise RuntimeError(
            "单层通道不能脱离依赖图独立剪枝，请调用 global_pruning"
        )

    def global_pruning(
        self,
        amount: float = 0.2,
        method: str = "l1",
    ) -> StructuralPruningMetrics:
        """Physically prune the complete dependency graph."""
        self.last_metrics = prune_structural_channels(
            self.model,
            amount,
            method,
            self.config,
        )
        return self.last_metrics


Pruner = ModelPruner

__all__ = ["ModelPruner", "Pruner", "ChannelPruner"]
