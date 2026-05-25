#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
日志分析工具
分析训练日志、错误日志，提取关键信息和模式
无需联网
"""

import logging
import re
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime
import json


class LogAnalyzer:
    """
    日志分析器
    分析各种日志文件，提取关键信息
    """

    def __init__(self, logger: Optional[logging.Logger] = None):
        """
        初始化分析器

        Args:
            logger: 日志记录器
        """
        self.logger = logger or logging.getLogger(__name__)

        # 错误模式
        self.error_patterns = {
            "cuda_out_of_memory": r"CUDA out of memory|RuntimeError.*CUDA",
            "file_not_found": r"FileNotFoundError|No such file or directory",
            "import_error": r"ImportError|ModuleNotFoundError",
            "value_error": r"ValueError",
            "key_error": r"KeyError",
            "timeout": r"Timeout|timeout",
            "connection_error": r"ConnectionError|Connection refused",
        }

    def analyze_training_log(self, log_file: str) -> Dict[str, Any]:
        """
        分析训练日志

        Args:
            log_file: 日志文件路径

        Returns:
            分析结果
        """
        log_path = Path(log_file)
        if not log_path.exists():
            return {"success": False, "error": f"日志文件不存在: {log_file}"}

        try:
            with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
                lines = f.readlines()

            # 提取关键信息
            epochs = []
            losses = {"train": [], "val": []}
            metrics = {"map50": [], "map50_95": [], "precision": [], "recall": []}
            errors = []
            warnings = []

            for line in lines:
                # 提取epoch信息
                epoch_match = re.search(r"epoch\s+(\d+)", line, re.IGNORECASE)
                if epoch_match:
                    epochs.append(int(epoch_match.group(1)))

                # 提取loss
                train_loss_match = re.search(r"train.*loss[:\s]+([\d.]+)", line, re.IGNORECASE)
                if train_loss_match:
                    losses["train"].append(float(train_loss_match.group(1)))

                val_loss_match = re.search(r"val.*loss[:\s]+([\d.]+)", line, re.IGNORECASE)
                if val_loss_match:
                    losses["val"].append(float(val_loss_match.group(1)))

                # 提取指标
                map50_match = re.search(r"mAP50[:\s]+([\d.]+)", line, re.IGNORECASE)
                if map50_match:
                    metrics["map50"].append(float(map50_match.group(1)))

                map50_95_match = re.search(r"mAP50-95[:\s]+([\d.]+)", line, re.IGNORECASE)
                if map50_95_match:
                    metrics["map50_95"].append(float(map50_95_match.group(1)))

                # 提取错误
                if "ERROR" in line or "Error" in line:
                    errors.append(line.strip())

                # 提取警告
                if "WARNING" in line or "Warning" in line:
                    warnings.append(line.strip())

            # 分析趋势
            loss_trend = self._analyze_trend(losses["train"]) if losses["train"] else "unknown"
            metric_trend = self._analyze_trend(metrics["map50"]) if metrics["map50"] else "unknown"

            # 检测问题
            issues = []
            if losses["train"] and losses["val"]:
                if len(losses["train"]) > 10:
                    recent_train = losses["train"][-10:]
                    recent_val = losses["val"][-10:] if len(losses["val"]) >= 10 else losses["val"]
                    if recent_val and max(recent_val) > max(recent_train) * 1.5:
                        issues.append("可能存在过拟合：验证损失明显高于训练损失")

            if errors:
                error_types = self._classify_errors(errors)
                for error_type, count in error_types.items():
                    if count > 5:
                        issues.append(f"频繁出现 {error_type} 错误（{count}次）")

            return {
                "success": True,
                "total_epochs": len(epochs),
                "losses": {
                    "train": losses["train"],
                    "val": losses["val"],
                    "final_train_loss": losses["train"][-1] if losses["train"] else None,
                    "final_val_loss": losses["val"][-1] if losses["val"] else None,
                    "trend": loss_trend,
                },
                "metrics": {
                    "map50": metrics["map50"],
                    "map50_95": metrics["map50_95"],
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "best_map50": max(metrics["map50"]) if metrics["map50"] else None,
                    "trend": metric_trend,
                },
                "errors": {
                    "total": len(errors),
                    "types": self._classify_errors(errors),
                    "recent": errors[-10:] if len(errors) > 10 else errors,
                },
                "warnings": {"total": len(warnings), "recent": warnings[-10:] if len(warnings) > 10 else warnings},
                "issues": issues,
            }

        except Exception as e:
            self.logger.error(f"分析训练日志失败: {e}")
            return {"success": False, "error": str(e)}

    def analyze_error_log(self, log_file: str) -> Dict[str, Any]:
        """
        分析错误日志

        Args:
            log_file: 日志文件路径

        Returns:
            分析结果
        """
        log_path = Path(log_file)
        if not log_path.exists():
            return {"success": False, "error": f"日志文件不存在: {log_file}"}

        try:
            with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
                lines = f.readlines()

            # 分类错误
            error_by_type = defaultdict(list)
            error_timestamps = []

            for line in lines:
                if "ERROR" in line or "Error" in line or "Exception" in line:
                    # 提取时间戳
                    timestamp_match = re.search(r"(\d{4}-\d{2}-\d{2}[\s\d:]+)", line)
                    if timestamp_match:
                        error_timestamps.append(timestamp_match.group(1))

                    # 分类错误
                    for error_type, pattern in self.error_patterns.items():
                        if re.search(pattern, line, re.IGNORECASE):
                            error_by_type[error_type].append(line.strip())
                            break
                    else:
                        error_by_type["other"].append(line.strip())

            # 统计
            error_counts = {k: len(v) for k, v in error_by_type.items()}
            most_common_error = max(error_counts.items(), key=lambda x: x[1])[0] if error_counts else None

            return {
                "success": True,
                "total_errors": len(error_timestamps),
                "error_by_type": error_counts,
                "most_common_error": most_common_error,
                "error_details": dict(error_by_type),
                "error_timestamps": error_timestamps[:100],  # 最多100个
            }

        except Exception as e:
            self.logger.error(f"分析错误日志失败: {e}")
            return {"success": False, "error": str(e)}

    def _analyze_trend(self, values: List[float]) -> str:
        """分析趋势"""
        if len(values) < 2:
            return "unknown"

        # 计算最近10个值的趋势
        recent = values[-10:] if len(values) >= 10 else values

        if len(recent) < 2:
            return "unknown"

        # 简单线性趋势
        first_half = recent[: len(recent) // 2]
        second_half = recent[len(recent) // 2 :]

        avg_first = sum(first_half) / len(first_half)
        avg_second = sum(second_half) / len(second_half)

        if avg_second < avg_first * 0.95:
            return "decreasing"  # 下降（loss下降或指标上升）
        elif avg_second > avg_first * 1.05:
            return "increasing"  # 上升（loss上升或指标下降）
        else:
            return "stable"

    def _classify_errors(self, errors: List[str]) -> Dict[str, int]:
        """分类错误"""
        error_types = Counter()

        for error in errors:
            classified = False
            for error_type, pattern in self.error_patterns.items():
                if re.search(pattern, error, re.IGNORECASE):
                    error_types[error_type] += 1
                    classified = True
                    break

            if not classified:
                error_types["other"] += 1

        return dict(error_types)

    def generate_summary_report(self, log_files: List[str], output_path: Optional[str] = None) -> str:
        """
        生成汇总报告

        Args:
            log_files: 日志文件列表
            output_path: 输出路径

        Returns:
            报告文本
        """
        report_lines = []
        report_lines.append("=" * 60)
        report_lines.append("日志分析汇总报告")
        report_lines.append("=" * 60)
        report_lines.append("")

        total_errors = 0
        all_error_types = Counter()

        for log_file in log_files:
            log_path = Path(log_file)
            if not log_path.exists():
                continue

            report_lines.append(f"日志文件: {log_path.name}")

            # 分析错误日志
            error_analysis = self.analyze_error_log(str(log_path))
            if error_analysis.get("success"):
                total_errors += error_analysis["total_errors"]
                for error_type, count in error_analysis["error_by_type"].items():
                    all_error_types[error_type] += count

                report_lines.append(f"  总错误数: {error_analysis['total_errors']}")
                report_lines.append(f"  最常见错误: {error_analysis['most_common_error']}")

            report_lines.append("")

        report_lines.append("总体统计:")
        report_lines.append(f"  总错误数: {total_errors}")
        report_lines.append("  错误类型分布:")
        for error_type, count in all_error_types.most_common():
            report_lines.append(f"    {error_type}: {count}")

        report_text = "\n".join(report_lines)

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(report_text)
            self.logger.info(f"汇总报告已保存: {output_path}")

        return report_text


def create_log_analyzer(logger: Optional[logging.Logger] = None) -> LogAnalyzer:
    """
    创建日志分析器

    Args:
        logger: 日志记录器

    Returns:
        分析器实例
    """
    return LogAnalyzer(logger)
