#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
评估结果汇总工具
汇总最近N次评估结果，生成对比报告
"""

import json
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime

# ✅ 统一日志和错误处理导入
try:
    from yolov8.utils.common.standardized_logger import get_logger
    from yolov8.utils.common.error_management import handle_file_errors

    logger = get_logger(__name__)
except ImportError:
    import logging

    def handle_file_errors(func):
        return func

    logger = logging.getLogger(__name__)


class EvalReportGenerator:
    """评估报告生成器"""

    def __init__(self, eval_results_dir: str | Path | None = None):
        """
        初始化报告生成器

        Args:
            eval_results_dir: 评估结果目录
        """
        if eval_results_dir is None:
            from yolov8.utils.common.path import get_path_helper

            eval_results_dir = get_path_helper().get_output_root(create=False) / "eval_results"
        self.eval_results_dir = Path(eval_results_dir)
        self.eval_results_dir.mkdir(parents=True, exist_ok=True)

    @handle_file_errors
    def save_eval_result(
        self, model_path: str, metrics: Dict[str, Any], eval_config: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        保存单次评估结果

        Args:
            model_path: 模型路径
            metrics: 评估指标字典
            eval_config: 评估配置

        Returns:
            保存的文件路径
        """
        result_data = {
            "timestamp": datetime.now().isoformat(),
            "model_path": model_path,
            "metrics": metrics,
            "config": eval_config or {},
        }

        # 生成文件名
        model_name = Path(model_path).stem
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"eval_{model_name}_{timestamp}.json"
        filepath = self.eval_results_dir / filename

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(result_data, f, indent=2, ensure_ascii=False)

        return str(filepath)

    @handle_file_errors
    def generate_report(self, top_n: int = 10, metric: str = "map50", minimize: bool = False) -> Dict[str, Any]:
        """
        生成评估汇总报告

        Args:
            top_n: 返回前N个结果
            metric: 排序指标 ('map50', 'map50_95', 'precision', 'recall')
            minimize: 是否按最小值排序（False表示按最大值排序）

        Returns:
            汇总报告字典
        """
        # 加载所有评估结果
        eval_files = sorted(self.eval_results_dir.glob("eval_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)

        results = []
        for eval_file in eval_files:
            try:
                with open(eval_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    results.append(data)
            except Exception as e:
                logger.warning(f"加载评估结果失败 {eval_file}: {e}")

        if not results:
            return {"total_count": 0, "top_results": [], "summary": {}}

        # 按指标排序
        def get_metric_value(result: Dict[str, Any]) -> float:
            metrics = result.get("metrics", {})
            if metric == "map50":
                return metrics.get("map50", 0.0) or 0.0
            elif metric == "map50_95":
                return metrics.get("map50_95", 0.0) or 0.0
            elif metric == "precision":
                return metrics.get("precision", 0.0) or 0.0
            elif metric == "recall":
                return metrics.get("recall", 0.0) or 0.0
            return 0.0

        results.sort(key=get_metric_value, reverse=not minimize)
        top_results = results[:top_n]

        # 计算统计信息
        all_map50 = [get_metric_value(r) for r in results if metric == "map50"]
        all_map50_95 = [r.get("metrics", {}).get("map50_95", 0.0) or 0.0 for r in results]

        summary = {
            "total_evaluations": len(results),
            "best_map50": max(all_map50) if all_map50 else 0.0,
            "best_map50_95": max(all_map50_95) if all_map50_95 else 0.0,
            "avg_map50": sum(all_map50) / len(all_map50) if all_map50 else 0.0,
            "avg_map50_95": sum(all_map50_95) / len(all_map50_95) if all_map50_95 else 0.0,
        }

        return {
            "total_count": len(results),
            "top_results": top_results,
            "summary": summary,
            "generated_at": datetime.now().isoformat(),
        }

    def print_report(self, top_n: int = 10, metric: str = "map50"):
        """
        打印评估报告到控制台

        Args:
            top_n: 显示前N个结果
            metric: 排序指标
        """
        report = self.generate_report(top_n=top_n, metric=metric)

        # ✅ 使用logger记录，同时保留print()用于直接输出
        report_lines = [
            "\n" + "=" * 60,
            "评估结果汇总报告",
            "=" * 60,
            f"总评估次数: {report['total_count']}",
            "\n统计信息:",
        ]
        summary = report["summary"]
        report_lines.extend(
            [
                f"  最佳 mAP50: {summary.get('best_map50', 0):.4f}",
                f"  最佳 mAP50-95: {summary.get('best_map50_95', 0):.4f}",
                f"  平均 mAP50: {summary.get('avg_map50', 0):.4f}",
                f"  平均 mAP50-95: {summary.get('avg_map50_95', 0):.4f}",
            ]
        )

        if report["top_results"]:
            report_lines.append(f"\n前 {top_n} 个最佳结果（按 {metric} 排序）:")
            for idx, result in enumerate(report["top_results"], 1):
                metrics = result.get("metrics", {})
                report_lines.extend(
                    [
                        f"\n{idx}. {result.get('model_path', '-')}",
                        f"   时间: {result.get('timestamp', '-')}",
                        f"   mAP50: {metrics.get('map50', '-')}",
                        f"   mAP50-95: {metrics.get('map50_95', '-')}",
                        f"   Precision: {metrics.get('precision', '-')}",
                        f"   Recall: {metrics.get('recall', '-')}",
                    ]
                )

        report_lines.append("\n" + "=" * 60)

        # 同时输出到logger和print
        for line in report_lines:
            logger.info(line)
            print(line)
