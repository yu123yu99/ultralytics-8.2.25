#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Batch evaluation and model comparison methods for ModelEvaluator."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional


def batch_evaluate(
        self, model_paths: List[str], data_config: Optional[str] = None, **eval_kwargs
    ) -> Dict[str, Dict[str, Any]]:
        """
        批量评估多个模型（增强版：新增功能）

        Args:
            model_paths: 模型文件路径列表
            data_config: 数据集配置文件路径
            **eval_kwargs: 其他评估参数

        Returns:
            批量评估结果字典 {model_path: evaluation_results}
        """
        self.logger.info("=" * 60)
        self.logger.info(f"开始批量评估 {len(model_paths)} 个模型")
        self.logger.info("=" * 60)

        import time

        batch_start = time.time()
        results = {}
        successful = 0
        failed = 0

        for i, model_path in enumerate(model_paths, 1):
            self.logger.info(f"\n[{i}/{len(model_paths)}] 评估模型: {model_path}")
            try:
                eval_results = self.evaluate_model(model_path=model_path, data_config=data_config, **eval_kwargs)
                results[model_path] = eval_results
                successful += 1
            except Exception as e:
                self.logger.error(f"评估模型 {model_path} 失败: {e}")
                results[model_path] = {"error": str(e)}
                failed += 1

        batch_time = time.time() - batch_start
        self.logger.info("\n" + "=" * 60)
        self.logger.info("批量评估完成")
        self.logger.info(f"成功: {successful}, 失败: {failed}")
        self.logger.info(f"总耗时: {batch_time:.2f}秒")
        self.logger.info("=" * 60)

        return results


def compare_models(
        self, model_paths: List[str], data_config: Optional[str] = None, **eval_kwargs
    ) -> Dict[str, Any]:
        """
        对比多个模型的性能

        Args:
            model_paths: 模型文件路径列表
            data_config: 数据集配置文件路径
            **eval_kwargs: 其他评估参数

        Returns:
            对比结果字典
        """
        self.logger.info("=" * 60)
        self.logger.info("开始多模型对比评估")
        self.logger.info("=" * 60)

        import time

        comparison_start = time.time()
        self._total_model_comparisons += 1

        comparison_results = {"models": [], "summary": {}}
        task_types_seen: set[str] = set()

        # 评估每个模型
        for i, model_path in enumerate(model_paths, 1):
            self.logger.info(f"\n评估模型 {i}/{len(model_paths)}: {Path(model_path).name}")
            results = self.evaluate_model(model_path, data_config, **eval_kwargs)

            if results:
                comparison_results["models"].append(
                    {
                        "model_path": model_path,
                        "model_name": Path(model_path).name,
                        "task_type": results.get("task_type", ""),
                        "task_label": results.get("task_label", ""),
                        "family": results.get("family", ""),
                        "version": results.get("version", ""),
                        "display_metrics": list(results.get("display_metrics", [])),
                        "primary_metric_label": str(results.get("primary_metric_label", "mAP50") or "mAP50"),
                        "primary_metric_value": float(results.get("primary_metric_value", 0.0) or 0.0),
                        "metrics": results["metrics"],
                        "speed": results["speed"],
                    }
                )
                task_types_seen.add(str(results.get("task_type", "") or "detect"))

        # 生成对比摘要
        if comparison_results["models"]:
            if len(task_types_seen) > 1:
                raise ValueError("当前对比页仅支持同一任务类型的模型一起对比，请先按任务分组后再比较。")
            # 找出最佳模型
            best_map50 = max(m["metrics"]["mAP50"] for m in comparison_results["models"])
            best_map50_95 = max(m["metrics"]["mAP50-95"] for m in comparison_results["models"])
            fastest = min(m["speed"]["inference"] for m in comparison_results["models"])

            comparison_results["summary"] = {
                "best_map50": best_map50,
                "best_map50_model": next(
                    m["model_name"] for m in comparison_results["models"] if m["metrics"]["mAP50"] == best_map50
                ),
                "best_map50_95": best_map50_95,
                "best_map50_95_model": next(
                    m["model_name"] for m in comparison_results["models"] if m["metrics"]["mAP50-95"] == best_map50_95
                ),
                "fastest": fastest,
                "fastest_model": next(
                    m["model_name"] for m in comparison_results["models"] if m["speed"]["inference"] == fastest
                ),
            }
            primary_metric_label = str(
                comparison_results["models"][0].get("primary_metric_label", "mAP50") or "mAP50"
            )
            best_primary_metric = max(
                float(m.get("primary_metric_value", 0.0) or 0.0)
                for m in comparison_results["models"]
            )
            comparison_results["summary"].update(
                {
                    "task_type": comparison_results["models"][0].get("task_type", "detect"),
                    "task_label": comparison_results["models"][0].get("task_label", "目标检测"),
                    "primary_metric_label": primary_metric_label,
                    "best_primary_metric": best_primary_metric,
                    "best_primary_metric_model": next(
                        m["model_name"]
                        for m in comparison_results["models"]
                        if abs(float(m.get("primary_metric_value", 0.0) or 0.0) - best_primary_metric) < 1e-5
                    ),
                    "metric_columns": [
                        label
                        for label, _ in comparison_results["models"][0].get("display_metrics", [])[:4]
                    ],
                }
            )

            # 打印对比摘要
            self.logger.info("\n" + "=" * 60)
            self.logger.info("模型对比摘要")
            self.logger.info("=" * 60)
            self.logger.info(
                f"{primary_metric_label}: {best_primary_metric:.4f} "
                f"({comparison_results['summary']['best_primary_metric_model']})"
            )
            self.logger.info(f"最快推理: {fastest:.2f}ms ({comparison_results['summary']['fastest_model']})")
            self.logger.info("=" * 60)

            # ✅ 新增：更新统计
            self._total_evaluation_time += time.time() - comparison_start

            # ✅ 新增：生成可视化图表
            try:
                from yolov8.utils.model_comparison import create_comparison_visualizer

                visualizer = create_comparison_visualizer(self.logger)

                # 生成柱状图对比
                chart_path = visualizer.compare_models_metrics(comparison_results)
                if chart_path:
                    self.logger.info(f"✓ 对比图表已生成: {chart_path}")

                # 生成雷达图
                radar_path = visualizer.compare_models_radar(comparison_results)
                if radar_path:
                    self.logger.info(f"✓ 雷达图已生成: {radar_path}")

            except Exception as e:
                self.logger.warning(f"生成可视化图表失败: {e}")

        return comparison_results


_BATCH_METHODS = ('batch_evaluate', 'compare_models')


def install_model_evaluator_batch(evaluator_cls) -> None:
    for name in _BATCH_METHODS:
        setattr(evaluator_cls, name, globals()[name])


__all__ = ["install_model_evaluator_batch"]
