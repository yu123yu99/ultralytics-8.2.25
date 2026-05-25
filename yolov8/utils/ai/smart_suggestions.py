#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
智能建议系统
基于用户行为和历史数据提供智能建议
"""

import logging
from typing import Dict, Optional, Any, List
from dataclasses import dataclass
from datetime import datetime, timedelta

try:
    from utils.common_init import init_common_modules

    config, logger, path_helper = init_common_modules()
except Exception:
    logger = logging.getLogger(__name__)
    config = None


@dataclass
class Suggestion:
    """建议"""

    suggestion_id: str
    category: str  # performance, optimization, workflow等
    title: str
    description: str
    priority: int  # 1-5, 5最高
    action_type: str  # action, info, warning
    action_command: Optional[str] = None


class SmartSuggestions:
    """智能建议系统"""

    def __init__(self, logger: Optional[logging.Logger] = None):
        """
        初始化智能建议系统

        Args:
            logger: 日志记录器
        """
        self.logger = logger or logging.getLogger(__name__)
        self.suggestions: List[Suggestion] = []

    def analyze_and_suggest(self, context: Dict[str, Any]) -> List[Suggestion]:
        """
        分析上下文并生成建议

        Args:
            context: 上下文信息（包含性能数据、资源使用等）

        Returns:
            建议列表
        """
        suggestions = []

        # 性能建议
        if "performance" in context:
            perf_suggestions = self.analyze_performance(context["performance"])
            suggestions.extend(perf_suggestions)

        # 资源建议
        if "resources" in context:
            resource_suggestions = self.analyze_resources(context["resources"])
            suggestions.extend(resource_suggestions)

        # 数据集建议
        if "dataset" in context:
            dataset_suggestions = self.analyze_dataset(context["dataset"])
            suggestions.extend(dataset_suggestions)

        # 模型建议
        if "model" in context:
            model_suggestions = self.analyze_model(context["model"])
            suggestions.extend(model_suggestions)

        # 按优先级排序
        suggestions.sort(key=lambda x: x.priority, reverse=True)

        self.suggestions = suggestions
        return suggestions

    def analyze_performance(self, performance_data: Dict) -> List[Suggestion]:
        """分析性能数据"""
        suggestions = []

        fps = performance_data.get("fps", 0)
        if fps < 10:
            suggestions.append(
                Suggestion(
                    suggestion_id="low_fps",
                    category="performance",
                    title="FPS较低",
                    description=f"当前FPS为{fps:.1f}，建议优化模型或降低输入分辨率",
                    priority=4,
                    action_type="warning",
                )
            )

        memory_usage = performance_data.get("memory_usage", 0)
        if memory_usage > 0.9:
            suggestions.append(
                Suggestion(
                    suggestion_id="high_memory",
                    category="performance",
                    title="内存使用率过高",
                    description=f"内存使用率为{memory_usage*100:.1f}%，建议减小批次大小",
                    priority=5,
                    action_type="warning",
                    action_command="reduce_batch_size",
                )
            )

        return suggestions

    def analyze_resources(self, resources_data: Dict) -> List[Suggestion]:
        """分析资源数据"""
        suggestions = []

        disk_usage = resources_data.get("disk_usage", 0)
        if disk_usage > 0.9:
            suggestions.append(
                Suggestion(
                    suggestion_id="low_disk_space",
                    category="resources",
                    title="磁盘空间不足",
                    description=f"磁盘使用率为{disk_usage*100:.1f}%，建议清理临时文件",
                    priority=5,
                    action_type="action",
                    action_command="clean_temp_files",
                )
            )

        return suggestions

    def analyze_dataset(self, dataset_data: Dict) -> List[Suggestion]:
        """分析数据集"""
        suggestions = []

        class_imbalance = dataset_data.get("class_imbalance", {})
        if class_imbalance:
            max_ratio = max(class_imbalance.values()) if class_imbalance.values() else 0
            if max_ratio > 0.5:
                suggestions.append(
                    Suggestion(
                        suggestion_id="class_imbalance",
                        category="dataset",
                        title="类别不平衡",
                        description="数据集存在严重的类别不平衡，建议使用数据增强或重新采样",
                        priority=3,
                        action_type="info",
                    )
                )

        return suggestions

    def analyze_model(self, model_data: Dict) -> List[Suggestion]:
        """分析模型"""
        suggestions = []

        model_size = model_data.get("size_mb", 0)
        if model_size > 500:
            suggestions.append(
                Suggestion(
                    suggestion_id="large_model",
                    category="model",
                    title="模型文件较大",
                    description=f"模型大小为{model_size:.1f}MB，建议使用模型压缩",
                    priority=2,
                    action_type="info",
                    action_command="compress_model",
                )
            )

        return suggestions

    def get_suggestions_by_category(self, category: str) -> List[Suggestion]:
        """按类别获取建议"""
        return [s for s in self.suggestions if s.category == category]

    def get_high_priority_suggestions(self, min_priority: int = 4) -> List[Suggestion]:
        """获取高优先级建议"""
        return [s for s in self.suggestions if s.priority >= min_priority]


def create_smart_suggestions(logger: Optional[logging.Logger] = None) -> SmartSuggestions:
    """创建智能建议系统"""
    return SmartSuggestions(logger)
