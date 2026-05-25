#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Statistics and lifecycle methods for ModelEvaluator."""

from __future__ import annotations

from typing import Any, Dict


def get_statistics(self) -> Dict[str, Any]:
        """
        获取评估器统计信息（增强版：新增功能）

        Returns:
            统计字典
        """
        stats = {
            "total_evaluations": self._total_evaluations,
            "total_model_comparisons": self._total_model_comparisons,
            "successful_evaluations": self._successful_evaluations,
            "failed_evaluations": self._failed_evaluations,
            "success_rate": (
                self._successful_evaluations / self._total_evaluations if self._total_evaluations > 0 else 0.0
            ),
            "total_evaluation_time": self._total_evaluation_time,
            "average_evaluation_time": (
                self._total_evaluation_time / self._total_evaluations if self._total_evaluations > 0 else 0.0
            ),
        }
        return stats


def reset_statistics(self):
        """重置统计信息（增强版：新增功能）"""
        self._total_evaluations = 0
        self._total_model_comparisons = 0
        self._total_evaluation_time = 0.0
        self._successful_evaluations = 0
        self._failed_evaluations = 0


def cleanup(self):
        """清理资源（增强版：新增功能）"""
        # 清理可能存在的临时资源（当前无强制资源需要释放）
        if getattr(self, "logger", None):
            self.logger.debug("Evaluator.cleanup() called: no resources to cleanup")


def __enter__(self):
        """上下文管理器入口（增强版：新增功能）"""
        return self


def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口（增强版：新增功能）"""
        self.cleanup()
        return False


_STATISTIC_METHODS = ('get_statistics', 'reset_statistics', 'cleanup', '__enter__', '__exit__')


def install_model_evaluator_statistics(evaluator_cls) -> None:
    for name in _STATISTIC_METHODS:
        setattr(evaluator_cls, name, globals()[name])


__all__ = ["install_model_evaluator_statistics"]
