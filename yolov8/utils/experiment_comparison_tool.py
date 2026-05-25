#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
实验对比工具
对比多个训练实验的结果，找出最佳配置
无需联网
"""

import logging
import json
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
from dataclasses import dataclass, field
from datetime import datetime
import re


@dataclass
class ExperimentResult:
    """实验结果"""

    experiment_id: str
    experiment_name: str
    config: Dict[str, Any]
    metrics: Dict[str, float]
    training_time: float
    timestamp: str
    model_path: Optional[str] = None


@dataclass
class ComparisonResult:
    """对比结果"""

    experiments: List[ExperimentResult]
    best_by_metric: Dict[str, ExperimentResult]
    best_overall: Optional[ExperimentResult]
    comparison_table: List[Dict[str, Any]]
    recommendations: List[str]


class ExperimentComparisonTool:
    """
    实验对比工具
    对比多个实验的结果
    """

    def __init__(self, experiments_dir: str = "runs/experiments", logger: Optional[logging.Logger] = None):
        """
        初始化对比工具

        Args:
            experiments_dir: 实验目录
            logger: 日志记录器
        """
        self.experiments_dir = Path(experiments_dir)
        self.logger = logger or logging.getLogger(__name__)

    def load_experiments(self, experiment_ids: Optional[List[str]] = None) -> List[ExperimentResult]:
        """
        加载实验数据

        Args:
            experiment_ids: 实验ID列表（None则加载所有）

        Returns:
            实验结果列表
        """
        experiments = []

        if not self.experiments_dir.exists():
            self.logger.warning(f"实验目录不存在: {self.experiments_dir}")
            return experiments

        # 查找所有实验目录
        for exp_dir in self.experiments_dir.iterdir():
            if not exp_dir.is_dir():
                continue

            exp_id = exp_dir.name
            if experiment_ids and exp_id not in experiment_ids:
                continue

            # 读取实验元数据
            metadata_file = exp_dir / "experiment_metadata.json"
            if not metadata_file.exists():
                continue

            try:
                with open(metadata_file, "r", encoding="utf-8") as f:
                    metadata = json.load(f)

                # 读取训练结果
                results_file = exp_dir / "results.json"
                metrics = {}
                if results_file.exists():
                    with open(results_file, "r", encoding="utf-8") as f:
                        results = json.load(f)
                        metrics = results.get("metrics", {})

                # 查找模型文件
                model_path = None
                for model_file in exp_dir.glob("*.pt"):
                    if "best" in model_file.name.lower():
                        model_path = str(model_file)
                        break

                experiment = ExperimentResult(
                    experiment_id=exp_id,
                    experiment_name=metadata.get("name", exp_id),
                    config=metadata.get("config", {}),
                    metrics=metrics,
                    training_time=metadata.get("training_time", 0),
                    timestamp=metadata.get("timestamp", ""),
                    model_path=model_path,
                )

                experiments.append(experiment)

            except Exception as e:
                self.logger.warning(f"加载实验 {exp_id} 失败: {e}")

        return experiments

    def compare_experiments(
        self, experiments: List[ExperimentResult], primary_metric: str = "map50"
    ) -> ComparisonResult:
        """
        对比实验

        Args:
            experiments: 实验结果列表
            primary_metric: 主要评估指标

        Returns:
            对比结果
        """
        if not experiments:
            return ComparisonResult(
                experiments=[], best_by_metric={}, best_overall=None, comparison_table=[], recommendations=[]
            )

        # 找出各指标的最佳实验
        best_by_metric = {}
        all_metrics = set()
        for exp in experiments:
            all_metrics.update(exp.metrics.keys())

        for metric in all_metrics:
            best_exp = max(experiments, key=lambda x: x.metrics.get(metric, 0))
            best_by_metric[metric] = best_exp

        # 找出总体最佳实验（基于主要指标）
        best_overall = None
        if primary_metric in all_metrics:
            best_overall = max(experiments, key=lambda x: x.metrics.get(primary_metric, 0))

        # 生成对比表
        comparison_table = []
        for exp in experiments:
            row = {
                "experiment_id": exp.experiment_id,
                "experiment_name": exp.experiment_name,
                "training_time": exp.training_time,
                **{metric: exp.metrics.get(metric, 0) for metric in all_metrics},
            }
            comparison_table.append(row)

        # 生成建议
        recommendations = self._generate_recommendations(experiments, best_by_metric, best_overall)

        return ComparisonResult(
            experiments=experiments,
            best_by_metric=best_by_metric,
            best_overall=best_overall,
            comparison_table=comparison_table,
            recommendations=recommendations,
        )

    def _generate_recommendations(
        self,
        experiments: List[ExperimentResult],
        best_by_metric: Dict[str, ExperimentResult],
        best_overall: Optional[ExperimentResult],
    ) -> List[str]:
        """生成建议"""
        recommendations = []

        if not experiments:
            return recommendations

        # 分析配置差异
        configs = [exp.config for exp in experiments]

        # 学习率分析
        lrs = [c.get("lr0") or c.get("learning_rate") for c in configs if c.get("lr0") or c.get("learning_rate")]
        if lrs and best_overall:
            best_lr = best_overall.config.get("lr0") or best_overall.config.get("learning_rate")
            if best_lr:
                recommendations.append(f"最佳学习率: {best_lr} (来自实验 {best_overall.experiment_name})")

        # 批次大小分析
        batch_sizes = [c.get("batch") or c.get("batch_size") for c in configs if c.get("batch") or c.get("batch_size")]
        if batch_sizes and best_overall:
            best_batch = best_overall.config.get("batch") or best_overall.config.get("batch_size")
            if best_batch:
                recommendations.append(f"最佳批次大小: {best_batch} (来自实验 {best_overall.experiment_name})")

        # 训练时间分析
        if len(experiments) > 1:
            fastest = min(experiments, key=lambda x: x.training_time)
            if fastest != best_overall:
                recommendations.append(f"最快训练: {fastest.experiment_name} ({fastest.training_time:.1f}小时)")

        # 多指标分析
        if len(best_by_metric) > 1:
            different_bests = len(set(best_by_metric.values()))
            if different_bests > 1:
                recommendations.append(f"不同指标的最佳实验不同，建议根据应用场景选择")

        return recommendations

    def generate_comparison_report(self, comparison: ComparisonResult, output_path: Optional[str] = None) -> str:
        """生成对比报告"""
        report_lines = []
        report_lines.append("=" * 60)
        report_lines.append("实验对比报告")
        report_lines.append("=" * 60)
        report_lines.append("")

        report_lines.append(f"对比实验数: {len(comparison.experiments)}")
        report_lines.append("")

        if comparison.best_overall:
            report_lines.append(f"总体最佳实验: {comparison.best_overall.experiment_name}")
            report_lines.append(f"  实验ID: {comparison.best_overall.experiment_id}")
            report_lines.append(f"  训练时间: {comparison.best_overall.training_time:.2f} 小时")
            report_lines.append("  主要指标:")
            for metric, value in comparison.best_overall.metrics.items():
                report_lines.append(f"    {metric}: {value:.4f}")
            report_lines.append("")

        report_lines.append("各指标最佳实验:")
        for metric, best_exp in comparison.best_by_metric.items():
            value = best_exp.metrics.get(metric, 0)
            report_lines.append(f"  {metric}: {best_exp.experiment_name} ({value:.4f})")
        report_lines.append("")

        report_lines.append("对比表:")
        report_lines.append(
            "  实验名称 | 训练时间 | "
            + " | ".join(set(m for exp in comparison.experiments for m in exp.metrics.keys()))
        )
        report_lines.append("  " + "-" * 60)
        for row in comparison.comparison_table:
            exp_name = row["experiment_name"]
            train_time = row["training_time"]
            metrics_str = " | ".join(
                [
                    f"{row.get(m, 0):.4f}"
                    for m in row.keys()
                    # ✅ 性能优化：使用set替代list
                    if m not in {"experiment_id", "experiment_name", "training_time"}
                ]
            )
            report_lines.append(f"  {exp_name} | {train_time:.2f}h | {metrics_str}")
        report_lines.append("")

        if comparison.recommendations:
            report_lines.append("建议:")
            for rec in comparison.recommendations:
                report_lines.append(f"  💡 {rec}")
            report_lines.append("")

        report_text = "\n".join(report_lines)

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(report_text)
            self.logger.info(f"对比报告已保存: {output_path}")

        return report_text


def create_experiment_comparison_tool(
    experiments_dir: str = "runs/experiments", logger: Optional[logging.Logger] = None
) -> ExperimentComparisonTool:
    """
    创建实验对比工具

    Args:
        experiments_dir: 实验目录
        logger: 日志记录器

    Returns:
        对比工具实例
    """
    return ExperimentComparisonTool(experiments_dir, logger)
