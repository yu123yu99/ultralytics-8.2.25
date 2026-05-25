#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Report export methods for ModelEvaluator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from yolov8.core.evaluator_metrics import _resolve_metric_rows
from yolov8.utils.yolo_family_adapter import task_type_to_label


def export_evaluation_report(self, results: Dict[str, Any], output_path: str, format: str = "json") -> bool:
        """
        导出评估报告

        Args:
            results: 评估结果字典
            output_path: 输出文件路径
            format: 导出格式 ('json', 'txt', 'markdown')

        Returns:
            是否成功
        """
        try:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)

            def _single_report_lines() -> tuple[list[str], list[tuple[str, float | None]]]:
                task_label = task_type_to_label(results.get("task_type"))
                metric_rows = _resolve_metric_rows(results)
                primary_metric_label = str(results.get("primary_metric_label", "mAP50") or "mAP50")
                lines = [
                    "模型评估报告",
                    "",
                    f"模型路径: {results.get('model_path', 'N/A')}",
                    f"数据集配置: {results.get('data_config', 'N/A')}",
                    f"任务类型: {task_label}",
                    f"模型家族: {results.get('family', '-') or '-'}",
                    f"模型版本: {results.get('version', '-') or '-'}",
                    f"主指标: {primary_metric_label}",
                    "",
                    "性能指标:",
                ]
                for label, value in metric_rows:
                    if value is not None:
                        lines.append(f"  {label}: {float(value):.4f}")
                if "speed" in results:
                    lines.extend(
                        [
                            "",
                            "速度指标:",
                            f"  预处理: {results['speed'].get('preprocess', 0):.2f}ms",
                            f"  推理: {results['speed'].get('inference', 0):.2f}ms",
                            f"  后处理: {results['speed'].get('postprocess', 0):.2f}ms",
                        ]
                    )
                return lines, metric_rows

            def _comparison_report_lines() -> tuple[list[str], list[str]]:
                summary = dict(results.get("summary", {}) or {})
                models = list(results.get("models", []) or [])
                task_label = str(summary.get("task_label") or "模型对比")
                primary_metric_label = str(summary.get("primary_metric_label", "mAP50") or "mAP50")
                metric_columns = [str(item) for item in summary.get("metric_columns", []) if str(item)]
                lines = [
                    "模型对比评估报告",
                    "",
                    f"任务类型: {task_label}",
                    f"主指标: {primary_metric_label}",
                    f"最佳模型: {summary.get('best_primary_metric_model', '-')}",
                    f"最佳主指标: {float(summary.get('best_primary_metric', 0.0) or 0.0):.4f}",
                    f"最快推理模型: {summary.get('fastest_model', '-')}",
                    f"最快推理时间: {float(summary.get('fastest', 0.0) or 0.0):.2f}ms",
                    "",
                    "模型详情:",
                ]
                table_lines = []
                if models:
                    header = ["模型", *metric_columns[:4], "推理(ms)"]
                    table_lines.append("| " + " | ".join(header) + " |")
                    table_lines.append("| " + " | ".join(["---"] * len(header)) + " |")
                    for model in models:
                        display_metrics = list(model.get("display_metrics", []) or [])
                        metric_map = {str(label): value for label, value in display_metrics}
                        row = [str(model.get("model_name", "-"))]
                        for label in metric_columns[:4]:
                            value = metric_map.get(label)
                            row.append("-" if value is None else f"{float(value):.4f}")
                        row.append(f"{float(model.get('speed', {}).get('inference', 0.0) or 0.0):.2f}")
                        table_lines.append("| " + " | ".join(row) + " |")
                        lines.append(
                            f"- {model.get('model_name', '-')}: {model.get('primary_metric_label', primary_metric_label)}="
                            f"{float(model.get('primary_metric_value', 0.0) or 0.0):.4f}"
                        )
                return lines, table_lines

            if format.lower() == "json":
                with open(output_path, "w", encoding="utf-8") as f:
                    json.dump(results, f, ensure_ascii=False, indent=2, default=str)

            elif format.lower() == "txt":
                with open(output_path, "w", encoding="utf-8") as f:
                    f.write("=" * 60 + "\n")
                    if "models" in results:
                        lines, table_lines = _comparison_report_lines()
                        f.write("\n".join(lines) + "\n")
                        if table_lines:
                            f.write("\n")
                            f.write("\n".join(table_lines) + "\n")
                    else:
                        lines, _metric_rows = _single_report_lines()
                        f.write("\n".join(lines) + "\n")
                    f.write("=" * 60 + "\n")

            elif format.lower() == "markdown":
                with open(output_path, "w", encoding="utf-8") as f:
                    if "models" in results:
                        lines, table_lines = _comparison_report_lines()
                        f.write("# 模型对比评估报告\n\n")
                        for line in lines[2:8]:
                            key, value = line.split(": ", 1)
                            f.write(f"**{key}**: {value}\n\n")
                        f.write("## 模型详情\n\n")
                        for line in lines[8:]:
                            f.write(f"{line}\n")
                        if table_lines:
                            f.write("\n## 指标对比表\n\n")
                            f.write("\n".join(table_lines) + "\n")
                    else:
                        lines, metric_rows = _single_report_lines()
                        f.write("# 模型评估报告\n\n")
                        for line in lines[2:8]:
                            key, value = line.split(": ", 1)
                            f.write(f"**{key}**: `{value}`\n\n")
                        f.write("## 性能指标\n\n")
                        f.write("| 指标 | 值 |\n")
                        f.write("|------|-----|\n")
                        for label, value in metric_rows:
                            if value is not None:
                                f.write(f"| {label} | {float(value):.4f} |\n")
                        if "speed" in results:
                            f.write("\n## 速度指标\n\n")
                            f.write("| 阶段 | 时间 (ms) |\n")
                            f.write("|------|----------|\n")
                            f.write(f"| 预处理 | {results['speed'].get('preprocess', 0):.2f} |\n")
                            f.write(f"| 推理 | {results['speed'].get('inference', 0):.2f} |\n")
                            f.write(f"| 后处理 | {results['speed'].get('postprocess', 0):.2f} |\n")

            self.logger.info(f"✓ 评估报告已导出到: {output_path}")
            return True

        except Exception as e:
            self.logger.error(f"导出评估报告失败: {e}")
            return False


_REPORT_METHODS = ("export_evaluation_report",)


def install_model_evaluator_report(evaluator_cls) -> None:
    for name in _REPORT_METHODS:
        setattr(evaluator_cls, name, globals()[name])


__all__ = ["install_model_evaluator_report"]
