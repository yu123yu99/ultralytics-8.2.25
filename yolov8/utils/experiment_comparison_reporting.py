"""Text report rendering for experiment comparisons."""

from __future__ import annotations

from typing import Any

from yolov8.utils.experiment_comparison_models import ComparisonResult


def render_comparison_report(comparison: ComparisonResult, *, precision: int) -> str:
    """Render a stable, human-readable report."""

    if not isinstance(comparison, ComparisonResult):
        raise TypeError("comparison must be a ComparisonResult")
    if isinstance(precision, bool) or not isinstance(precision, int) or not 0 <= precision <= 10:
        raise ValueError("precision must be an integer from 0 to 10")

    metric_names = sorted(
        {name for experiment in comparison.experiments for name in experiment.metrics}
    )
    lines = [
        "=" * 60,
        "实验对比报告",
        "=" * 60,
        "",
        f"对比实验数: {len(comparison.experiments)}",
        "",
    ]
    if comparison.best_overall is not None:
        best = comparison.best_overall
        lines.extend(
            [
                f"总体最佳实验: {best.experiment_name}",
                f"  实验ID: {best.experiment_id}",
                f"  训练时间: {_format_training_time(best.training_time)}",
                "  指标:",
            ]
        )
        lines.extend(
            f"    {name}: {_format_metric(best.metrics[name], precision)}"
            for name in sorted(best.metrics)
        )
        lines.append("")

    lines.append("各指标最佳实验:")
    if comparison.best_by_metric:
        for name in sorted(comparison.best_by_metric):
            experiment = comparison.best_by_metric[name]
            lines.append(
                f"  {name}: {experiment.experiment_name} "
                f"({_format_metric(experiment.metrics[name], precision)})"
            )
    else:
        lines.append("  无可用指标")
    lines.append("")

    lines.append("对比表:")
    headers = ["实验名称", "训练时间", *metric_names]
    lines.append("  " + " | ".join(headers))
    lines.append("  " + "-" * max(60, len(" | ".join(headers))))
    if comparison.comparison_table:
        for row in comparison.comparison_table:
            values = [
                str(row["experiment_name"]),
                _format_training_time(row["training_time"]),
                *[_format_optional_metric(row.get(name), precision) for name in metric_names],
            ]
            lines.append("  " + " | ".join(values))
    else:
        lines.append("  无实验")
    lines.append("")

    if comparison.recommendations:
        lines.append("建议:")
        lines.extend(f"  - {recommendation}" for recommendation in comparison.recommendations)
        lines.append("")
    return "\n".join(lines)


def _format_training_time(value: Any) -> str:
    return f"{float(value):.2f} 小时" if float(value) > 0 else "未记录"


def _format_metric(value: float, precision: int) -> str:
    return f"{value:.{precision}f}"


def _format_optional_metric(value: Any, precision: int) -> str:
    return "-" if value is None else _format_metric(float(value), precision)


__all__ = ["render_comparison_report"]
