"""Dataset-backed quality gate for structurally pruned checkpoints."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from yolov8.optimization.pruning_config import StructuralPruningConfig


@dataclass(frozen=True)
class PruningQualityMetrics:
    """Measured detection quality before and after structural pruning."""

    baseline_map50: float
    pruned_map50: float

    @property
    def map50_retention(self) -> float:
        return self.pruned_map50 / self.baseline_map50

    @property
    def map50_drop(self) -> float:
        return self.baseline_map50 - self.pruned_map50


def _default_loader(path: str) -> Any:
    from ultralytics import YOLO

    return YOLO(path)


def _extract_map50(result: Any) -> float:
    box = getattr(result, "box", None)
    value = getattr(box, "map50", None)
    if value is None and isinstance(result, Mapping):
        nested = result.get("metrics")
        payloads = [
            candidate
            for candidate in (nested, result)
            if isinstance(candidate, Mapping)
        ]
        for payload in payloads:
            for key in ("mAP50", "map50", "metrics/mAP50(B)"):
                if key in payload:
                    value = payload[key]
                    break
            if value is not None:
                break
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeError("模型评估结果缺少有效 mAP50")
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise RuntimeError("模型评估返回了非法 mAP50")
    return number


def _evaluate(
    checkpoint_path: Path,
    data_config: Path,
    config: StructuralPruningConfig,
    loader: Callable[[str], Any],
    run_name: str,
) -> float:
    try:
        wrapper = loader(str(checkpoint_path))
        result = wrapper.val(
            data=str(data_config),
            imgsz=config.image_size,
            batch=config.evaluation_batch,
            workers=config.evaluation_workers,
            device=config.evaluation_device,
            plots=False,
            verbose=False,
            project=config.evaluation_output_root,
            name=run_name,
            exist_ok=False,
        )
    except Exception as exc:
        raise RuntimeError(
            f"无法评估剪枝质量: {checkpoint_path}"
        ) from exc
    return _extract_map50(result)


def evaluate_pruning_quality(
    source_path: str | Path,
    pruned_path: str | Path,
    data_config: str | Path,
    config: StructuralPruningConfig,
    *,
    loader_factory: Callable[[str], Any] | None = None,
) -> PruningQualityMetrics:
    """Evaluate both checkpoints and reject unproven or excessive quality loss."""
    source = Path(source_path).expanduser()
    pruned = Path(pruned_path).expanduser()
    dataset = Path(data_config).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"源模型不存在: {source}")
    if not pruned.is_file():
        raise FileNotFoundError(f"剪枝模型不存在: {pruned}")
    if not dataset.is_file():
        raise FileNotFoundError(f"数据集配置不存在: {dataset}")

    loader = loader_factory or _default_loader
    baseline_map50 = _evaluate(
        source,
        dataset,
        config,
        loader,
        f"{source.stem}_baseline",
    )
    if baseline_map50 < config.minimum_baseline_map50:
        raise RuntimeError(
            f"基线 mAP50 {baseline_map50:.4f} 低于可验收下限 "
            f"{config.minimum_baseline_map50:.4f}"
        )
    pruned_map50 = _evaluate(
        pruned,
        dataset,
        config,
        loader,
        f"{pruned.stem}_pruned",
    )
    metrics = PruningQualityMetrics(
        baseline_map50=baseline_map50,
        pruned_map50=pruned_map50,
    )
    if metrics.map50_retention < config.minimum_map50_retention:
        raise RuntimeError(
            f"剪枝 mAP50 保留率 {metrics.map50_retention:.2%} "
            f"低于最低要求 {config.minimum_map50_retention:.2%}"
        )
    return metrics


__all__ = [
    "PruningQualityMetrics",
    "evaluate_pruning_quality",
]
