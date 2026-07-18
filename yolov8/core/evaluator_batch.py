#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Batch evaluation and model comparison methods for ``ModelEvaluator``."""
from __future__ import annotations

from collections.abc import Callable
import math
from pathlib import Path
import time
from typing import Any, Optional


class EvaluationCancelledError(RuntimeError):
    """Raised when a batch evaluation receives a cooperative stop request."""


def _raise_if_cancelled(should_cancel: Callable[[], bool] | None) -> None:
    if should_cancel is not None and should_cancel():
        raise EvaluationCancelledError("模型对比已取消")


def _finite_float(value: Any, field_name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field_name} 不是有效数值: {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{field_name} 必须是有限数值: {value!r}")
    return number


def _comparison_row(model_path: str, results: dict[str, Any]) -> dict[str, Any]:
    display_metrics: list[tuple[str, float | None]] = []
    for item in list(results.get("display_metrics", []) or []):
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        label = str(item[0] or "指标")
        raw_value = item[1]
        value = None if raw_value is None else _finite_float(raw_value, label)
        display_metrics.append((label, value))

    primary_metric_label = str(results.get("primary_metric_label", "") or "")
    if not primary_metric_label and display_metrics:
        primary_metric_label = display_metrics[0][0]
    primary_metric_label = primary_metric_label or "主指标"

    raw_primary_metric = results.get("primary_metric_value")
    if raw_primary_metric in (None, ""):
        raw_primary_metric = next(
            (value for _label, value in display_metrics if value is not None),
            None,
        )
    if raw_primary_metric is None:
        raise ValueError(f"模型 {Path(model_path).name} 未返回主评估指标")

    raw_speed = results.get("speed", {})
    speed = dict(raw_speed) if isinstance(raw_speed, dict) else {}
    speed["inference"] = _finite_float(
        speed.get("inference"),
        f"模型 {Path(model_path).name} 的推理耗时",
    )

    raw_metrics = results.get("metrics", {})
    metrics = dict(raw_metrics) if isinstance(raw_metrics, dict) else {}
    return {
        "model_path": model_path,
        "model_name": Path(model_path).name,
        "task_type": str(results.get("task_type", "") or "detect"),
        "task_label": str(results.get("task_label", "") or ""),
        "family": str(results.get("family", "") or ""),
        "version": str(results.get("version", "") or ""),
        "display_metrics": display_metrics,
        "primary_metric_label": primary_metric_label,
        "primary_metric_value": _finite_float(raw_primary_metric, primary_metric_label),
        "metrics": metrics,
        "speed": speed,
    }


def _best_model(rows: list[dict[str, Any]], value_key: str) -> tuple[float, str]:
    best = max(rows, key=lambda row: float(row[value_key]))
    return float(best[value_key]), str(best["model_name"])


def _optional_metric_summary(
    rows: list[dict[str, Any]],
    metric_key: str,
    value_name: str,
    model_name: str,
) -> dict[str, Any]:
    values: list[tuple[dict[str, Any], float]] = []
    for row in rows:
        raw_value = row["metrics"].get(metric_key)
        if raw_value in (None, ""):
            return {}
        values.append((row, _finite_float(raw_value, metric_key)))
    best_row, best_value = max(values, key=lambda item: item[1])
    return {value_name: best_value, model_name: best_row["model_name"]}


def batch_evaluate(
    self,
    model_paths: list[str],
    data_config: Optional[str] = None,
    should_cancel: Callable[[], bool] | None = None,
    **eval_kwargs,
) -> dict[str, dict[str, Any]]:
    """依次评估多个模型，并保留每个模型的成功或失败结果。"""
    self.logger.info("=" * 60)
    self.logger.info(f"开始批量评估 {len(model_paths)} 个模型")
    self.logger.info("=" * 60)

    batch_start = time.monotonic()
    results: dict[str, dict[str, Any]] = {}
    successful = 0
    failed = 0
    for index, model_path in enumerate(model_paths, 1):
        _raise_if_cancelled(should_cancel)
        self.logger.info(f"[{index}/{len(model_paths)}] 评估模型: {model_path}")
        try:
            result = self.evaluate_model(
                model_path=model_path,
                data_config=data_config,
                **eval_kwargs,
            )
            if not result:
                raise RuntimeError("评估未返回结果")
            results[model_path] = result
            successful += 1
        except EvaluationCancelledError:
            raise
        except Exception as exc:
            self.logger.error(f"评估模型 {model_path} 失败: {exc}")
            results[model_path] = {"error": str(exc)}
            failed += 1
        _raise_if_cancelled(should_cancel)

    self.logger.info("批量评估完成")
    self.logger.info(f"成功: {successful}, 失败: {failed}")
    self.logger.info(f"总耗时: {time.monotonic() - batch_start:.2f} 秒")
    return results


def compare_models(
    self,
    model_paths: list[str],
    data_config: Optional[str] = None,
    should_cancel: Callable[[], bool] | None = None,
    generate_comparison_charts: bool = True,
    **eval_kwargs,
) -> dict[str, Any]:
    """在同一数据集上评估同任务模型并生成任务感知的对比摘要。"""
    if len(model_paths) < 2:
        raise ValueError("模型对比至少需要两个模型")

    self.logger.info("=" * 60)
    self.logger.info("开始多模型对比评估")
    self.logger.info("=" * 60)
    comparison_start = time.monotonic()
    self._total_model_comparisons += 1
    comparison_results: dict[str, Any] = {"models": [], "summary": {}}

    try:
        for index, model_path in enumerate(model_paths, 1):
            _raise_if_cancelled(should_cancel)
            self.logger.info(
                f"评估模型 {index}/{len(model_paths)}: {Path(model_path).name}"
            )
            results = self.evaluate_model(model_path, data_config, **eval_kwargs)
            if not isinstance(results, dict) or not results:
                raise RuntimeError(f"模型 {Path(model_path).name} 评估未返回有效结果")
            comparison_results["models"].append(_comparison_row(model_path, results))
            _raise_if_cancelled(should_cancel)

        rows: list[dict[str, Any]] = comparison_results["models"]
        task_types = {str(row["task_type"] or "detect") for row in rows}
        if len(task_types) > 1:
            raise ValueError("当前对比仅支持同一任务类型的模型，请按任务分组后重试")

        primary_labels = {str(row["primary_metric_label"]) for row in rows}
        if len(primary_labels) > 1:
            raise ValueError("模型返回的主指标不一致，无法生成可信对比结果")

        best_primary_metric, best_primary_model = _best_model(
            rows,
            "primary_metric_value",
        )
        fastest_row = min(rows, key=lambda row: float(row["speed"]["inference"]))
        fastest = float(fastest_row["speed"]["inference"])
        metric_columns = [label for label, _value in rows[0]["display_metrics"][:4]]
        summary = {
            "task_type": rows[0]["task_type"],
            "task_label": rows[0]["task_label"],
            "primary_metric_label": rows[0]["primary_metric_label"],
            "best_primary_metric": best_primary_metric,
            "best_primary_metric_model": best_primary_model,
            "fastest": fastest,
            "fastest_model": fastest_row["model_name"],
            "metric_columns": metric_columns,
        }
        summary.update(
            _optional_metric_summary(
                rows,
                "mAP50",
                "best_map50",
                "best_map50_model",
            )
        )
        summary.update(
            _optional_metric_summary(
                rows,
                "mAP50-95",
                "best_map50_95",
                "best_map50_95_model",
            )
        )
        comparison_results["summary"] = summary

        self.logger.info("模型对比摘要")
        self.logger.info(
            f"{summary['primary_metric_label']}: {best_primary_metric:.4f} "
            f"({best_primary_model})"
        )
        self.logger.info(f"最快推理: {fastest:.2f}ms ({fastest_row['model_name']})")

        _raise_if_cancelled(should_cancel)
        if generate_comparison_charts:
            try:
                from yolov8.utils.model_comparison import create_comparison_visualizer

                visualizer = create_comparison_visualizer(self.logger)
                chart_path = visualizer.compare_models_metrics(comparison_results)
                if chart_path:
                    self.logger.info(f"对比图表已生成: {chart_path}")
                _raise_if_cancelled(should_cancel)
                radar_path = visualizer.compare_models_radar(comparison_results)
                if radar_path:
                    self.logger.info(f"雷达图已生成: {radar_path}")
            except EvaluationCancelledError:
                raise
            except Exception as exc:
                self.logger.warning(f"生成可视化图表失败: {exc}")

        return comparison_results
    finally:
        self._total_evaluation_time += time.monotonic() - comparison_start


_BATCH_METHODS = ("batch_evaluate", "compare_models")


def install_model_evaluator_batch(evaluator_cls) -> None:
    for name in _BATCH_METHODS:
        setattr(evaluator_cls, name, globals()[name])


__all__ = ["EvaluationCancelledError", "install_model_evaluator_batch"]
