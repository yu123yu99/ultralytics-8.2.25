"""Validated edge-oriented INT8 optimization facade."""

from __future__ import annotations

import logging
import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable

from .optimizer import ModelOptimizer


MAP50_METRIC_KEY = "metrics/mAP50(B)"


def _validated_map50(results: Any, *, label: str) -> float:
    metrics = getattr(results, "results_dict", None)
    if not isinstance(metrics, Mapping):
        raise TypeError(f"{label} validation result must provide results_dict")
    if MAP50_METRIC_KEY not in metrics:
        raise KeyError(f"{label} validation result is missing {MAP50_METRIC_KEY}")
    raw_value = metrics[MAP50_METRIC_KEY]
    if isinstance(raw_value, bool):
        raise ValueError(f"{label} mAP50 must be numeric")
    try:
        value = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} mAP50 must be numeric") from exc
    if not math.isfinite(value):
        raise ValueError(f"{label} mAP50 must be finite")
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{label} mAP50 must be between 0 and 1")
    return value


class EdgeOptimizer:
    """Compatibility facade for verified ONNX QDQ edge artifacts."""

    def __init__(
        self,
        model_path: str | os.PathLike,
        *,
        logger: logging.Logger | None = None,
        config_manager: Any = None,
        optimizer_factory: Callable[..., Any] = ModelOptimizer,
    ) -> None:
        self.model_path = str(model_path)
        self.logger = logger or logging.getLogger(__name__)
        self.optimizer = optimizer_factory(
            self.model_path,
            logger=self.logger,
            config_manager=config_manager,
        )
        self.logger.info("边缘优化器已加载模型: %s", Path(self.model_path).name)

    def quantize_int8(
        self,
        data_cfg: str | os.PathLike,
        *,
        imgsz: int | None = None,
    ) -> str:
        """Create a verified static ONNX QDQ artifact for edge inference."""
        if not isinstance(data_cfg, (str, os.PathLike)) or not str(data_cfg).strip():
            raise ValueError("边缘 INT8 量化必须提供校准数据路径")

        artifact = self.optimizer.quantize_int8(
            imgsz=imgsz,
            calibration_data=data_cfg,
        )
        if isinstance(artifact, bool) or not isinstance(
            artifact,
            (str, os.PathLike),
        ):
            raise RuntimeError("边缘 INT8 后端未返回有效产物路径")

        artifact_path = Path(artifact)
        if artifact_path.suffix.lower() != ".onnx" or not artifact_path.is_file():
            raise RuntimeError(f"边缘 INT8 后端未生成有效 ONNX 文件: {artifact_path}")
        try:
            if artifact_path.resolve() == Path(self.model_path).resolve():
                raise RuntimeError("边缘 INT8 后端错误地返回了原模型")
        except OSError as exc:
            raise RuntimeError(f"无法验证边缘 INT8 产物: {artifact_path}") from exc

        self.logger.info("边缘 INT8 QDQ 量化完成: %s", artifact_path)
        return str(artifact_path)

    def analyze_quant_loss(
        self,
        val_results_fp32: Any,
        val_results_int8: Any,
    ) -> dict[str, float]:
        """Calculate absolute and relative mAP50 change after quantization."""
        map_fp32 = _validated_map50(val_results_fp32, label="FP32")
        map_int8 = _validated_map50(val_results_int8, label="INT8")
        if map_fp32 == 0.0:
            raise ValueError("FP32 mAP50 为 0，无法计算相对精度损失")

        absolute_drop = map_fp32 - map_int8
        return {
            "fp32_map": map_fp32,
            "int8_map": map_int8,
            "absolute_map_drop": absolute_drop,
            "precision_loss_pct": absolute_drop / map_fp32 * 100.0,
        }


def run_edge_optimization(
    model_path: str | os.PathLike,
    data_cfg: str | os.PathLike,
    *,
    imgsz: int | None = None,
) -> str:
    """Run the validated edge INT8 workflow."""
    return EdgeOptimizer(model_path).quantize_int8(
        data_cfg,
        imgsz=imgsz,
    )


__all__ = [
    "EdgeOptimizer",
    "MAP50_METRIC_KEY",
    "run_edge_optimization",
]
