#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型压缩建议工具
分析模型结构，推荐压缩策略（量化、剪枝等）
无需联网
"""

import logging
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
from dataclasses import dataclass, field
import json


@dataclass
class CompressionStrategy:
    """压缩策略"""

    strategy_name: str
    strategy_type: str  # 'quantization', 'pruning', 'distillation', 'architecture'
    description: str
    estimated_size_reduction: float  # 百分比
    estimated_speedup: float  # 倍数
    estimated_accuracy_drop: float  # 百分比
    difficulty: str  # 'easy', 'medium', 'hard'
    recommended: bool
    parameters: Dict[str, Any]


@dataclass
class CompressionRecommendation:
    """压缩建议"""

    model_path: str
    original_size_mb: float
    strategies: List[CompressionStrategy]
    recommended_combination: List[str]
    estimated_final_size_mb: float
    estimated_final_speedup: float
    estimated_final_accuracy_drop: float
    warnings: List[str]
    step_by_step_guide: List[str]


class ModelCompressionAdvisor:
    """
    模型压缩建议器
    分析模型并提供压缩建议
    """

    def __init__(self, logger: Optional[logging.Logger] = None):
        """
        初始化建议器

        Args:
            logger: 日志记录器
        """
        self.logger = logger or logging.getLogger(__name__)

    def analyze_and_recommend(
        self,
        model_path: str,
        target_size_mb: Optional[float] = None,
        target_speedup: Optional[float] = None,
        max_accuracy_drop: float = 5.0,
    ) -> CompressionRecommendation:
        """
        分析模型并提供压缩建议

        Args:
            model_path: 模型路径
            target_size_mb: 目标模型大小（MB）
            target_speedup: 目标加速比
            max_accuracy_drop: 最大可接受的精度下降（%）

        Returns:
            压缩建议
        """
        model_file = Path(model_path)
        if not model_file.exists():
            raise FileNotFoundError(f"模型文件不存在: {model_path}")

        # 获取模型信息
        original_size_mb = model_file.stat().st_size / (1024 * 1024)
        model_name = model_file.stem

        # 识别模型类型
        model_type = self._identify_model_type(model_name, original_size_mb)

        # 生成压缩策略
        strategies = self._generate_strategies(
            model_type, original_size_mb, target_size_mb, target_speedup, max_accuracy_drop
        )

        # 推荐组合策略
        recommended_combination = self._recommend_combination(
            strategies, target_size_mb, target_speedup, max_accuracy_drop
        )

        # 计算最终预估
        final_size = original_size_mb
        final_speedup = 1.0
        final_accuracy_drop = 0.0

        for strategy_name in recommended_combination:
            strategy = next((s for s in strategies if s.strategy_name == strategy_name), None)
            if strategy:
                final_size *= 1 - strategy.estimated_size_reduction / 100
                final_speedup *= strategy.estimated_speedup
                final_accuracy_drop += strategy.estimated_accuracy_drop

        # 生成警告
        warnings = []
        if final_accuracy_drop > max_accuracy_drop:
            warnings.append(f"预估精度下降 ({final_accuracy_drop:.1f}%) 超过可接受范围 ({max_accuracy_drop}%)")

        if target_size_mb and final_size > target_size_mb * 1.1:
            warnings.append(f"预估最终大小 ({final_size:.1f}MB) 可能无法达到目标 ({target_size_mb}MB)")

        # 生成步骤指南
        step_by_step_guide = self._generate_step_by_step_guide(recommended_combination, strategies)

        return CompressionRecommendation(
            model_path=model_path,
            original_size_mb=original_size_mb,
            strategies=strategies,
            recommended_combination=recommended_combination,
            estimated_final_size_mb=final_size,
            estimated_final_speedup=final_speedup,
            estimated_final_accuracy_drop=final_accuracy_drop,
            warnings=warnings,
            step_by_step_guide=step_by_step_guide,
        )

    def _identify_model_type(self, model_name: str, model_size_mb: float) -> str:
        """识别模型类型"""
        model_name_lower = model_name.lower()

        if "yolov8n" in model_name_lower or (model_size_mb < 10):
            return "yolov8n"
        elif "yolov8s" in model_name_lower or (10 <= model_size_mb < 30):
            return "yolov8s"
        elif "yolov8m" in model_name_lower or (30 <= model_size_mb < 70):
            return "yolov8m"
        elif "yolov8l" in model_name_lower or (70 <= model_size_mb < 120):
            return "yolov8l"
        elif "yolov8x" in model_name_lower or (model_size_mb >= 120):
            return "yolov8x"
        else:
            return "unknown"

    def _generate_strategies(
        self,
        model_type: str,
        original_size_mb: float,
        target_size_mb: Optional[float],
        target_speedup: Optional[float],
        max_accuracy_drop: float,
    ) -> List[CompressionStrategy]:
        """生成压缩策略列表"""
        strategies = []

        # 1. INT8量化 (极致加速)
        strategies.append(
            CompressionStrategy(
                strategy_name="int8_quantization",
                strategy_type="quantization",
                description="INT8量化：极致加速，适用于 TensorRT 部署",
                estimated_size_reduction=75.0,
                estimated_speedup=2.5 if "yolov8x" in model_type else 2.0,
                estimated_accuracy_drop=1.5,
                difficulty="easy",
                recommended=True,
                parameters={"quantization_type": "int8", "calibration_samples": 100},
            )
        )

        # 2. FP16量化 (平衡推荐)
        strategies.append(
            CompressionStrategy(
                strategy_name="fp16_quantization",
                strategy_type="quantization",
                description="FP16量化：无损压缩，显著提升 GPU 推理效率",
                estimated_size_reduction=50.0,
                estimated_speedup=1.8,
                estimated_accuracy_drop=0.2,
                difficulty="easy",
                recommended=True,
                parameters={"quantization_type": "fp16"},
            )
        )

        # 3. 结构化剪枝 (针对大模型)
        is_large = model_type in ["yolov8m", "yolov8l", "yolov8x"]
        strategies.append(
            CompressionStrategy(
                strategy_name="structured_pruning",
                strategy_type="pruning",
                description="结构化剪枝：移除冗余通道，优化大模型推理",
                estimated_size_reduction=35.0 if is_large else 20.0,
                estimated_speedup=1.4 if is_large else 1.2,
                estimated_accuracy_drop=2.5,
                difficulty="medium",
                recommended=is_large,
                parameters={"pruning_ratio": 0.4 if is_large else 0.2, "pruning_method": "l1"},
            )
        )

        # 4. 知识蒸馏
        strategies.append(
            CompressionStrategy(
                strategy_name="knowledge_distillation",
                strategy_type="distillation",
                description="知识蒸馏：使用大模型指导小模型训练，减少模型大小",
                estimated_size_reduction=60.0,
                estimated_speedup=1.8,
                estimated_accuracy_drop=3.0,
                difficulty="hard",
                recommended=False,
                parameters={"teacher_model": "yolov8x", "temperature": 4.0},
            )
        )

        # 5. 模型架构优化
        if model_type in ["yolov8l", "yolov8x"]:
            strategies.append(
                CompressionStrategy(
                    strategy_name="architecture_optimization",
                    strategy_type="architecture",
                    description="架构优化：使用更小的backbone（如yolov8s）",
                    estimated_size_reduction=70.0,
                    estimated_speedup=2.5,
                    estimated_accuracy_drop=5.0,
                    difficulty="hard",
                    recommended=False,
                    parameters={"target_architecture": "yolov8s"},
                )
            )

        # 根据目标调整推荐
        if target_size_mb:
            target_reduction = (1 - target_size_mb / original_size_mb) * 100
            for strategy in strategies:
                if strategy.estimated_size_reduction >= target_reduction * 0.8:
                    strategy.recommended = True

        if target_speedup:
            for strategy in strategies:
                if strategy.estimated_speedup >= target_speedup * 0.8:
                    strategy.recommended = True

        return strategies

    def _recommend_combination(
        self,
        strategies: List[CompressionStrategy],
        target_size_mb: Optional[float],
        target_speedup: Optional[float],
        max_accuracy_drop: float,
    ) -> List[str]:
        """推荐组合策略"""
        # 优先选择推荐且难度低的策略
        recommended = [s for s in strategies if s.recommended and s.difficulty == "easy"]

        if not recommended:
            recommended = [s for s in strategies if s.recommended]

        if not recommended:
            # 如果没有推荐的，选择精度损失最小的
            recommended = sorted(strategies, key=lambda x: x.estimated_accuracy_drop)[:2]

        # 检查累计精度损失
        combination = []
        total_accuracy_drop = 0.0

        for strategy in recommended:
            if total_accuracy_drop + strategy.estimated_accuracy_drop <= max_accuracy_drop:
                combination.append(strategy.strategy_name)
                total_accuracy_drop += strategy.estimated_accuracy_drop
            else:
                break

        # 如果组合为空，至少选择一个
        if not combination:
            combination = [recommended[0].strategy_name]

        return combination

    def _generate_step_by_step_guide(self, combination: List[str], strategies: List[CompressionStrategy]) -> List[str]:
        """生成步骤指南"""
        guide = []

        guide.append("模型压缩步骤指南：")
        guide.append("")

        for i, strategy_name in enumerate(combination, 1):
            strategy = next((s for s in strategies if s.strategy_name == strategy_name), None)
            if strategy:
                guide.append(f"步骤 {i}: {strategy.description}")
                guide.append(f"  类型: {strategy.strategy_type}")
                guide.append(f"  预估大小减少: {strategy.estimated_size_reduction:.1f}%")
                guide.append(f"  预估加速: {strategy.estimated_speedup:.1f}x")
                guide.append(f"  预估精度下降: {strategy.estimated_accuracy_drop:.1f}%")

                if strategy.strategy_type == "quantization":
                    guide.append(
                        f"  执行命令: python main.py --optimize model.pt --quantize {strategy.parameters.get('quantization_type', 'int8')}"
                    )
                elif strategy.strategy_type == "pruning":
                    guide.append(
                        f"  执行命令: python main.py --optimize model.pt --prune --prune-ratio {strategy.parameters.get('pruning_ratio', 0.3)}"
                    )

                guide.append("")

        return guide


def create_model_compression_advisor(logger: Optional[logging.Logger] = None) -> ModelCompressionAdvisor:
    """
    创建模型压缩建议器

    Args:
        logger: 日志记录器

    Returns:
        建议器实例
    """
    return ModelCompressionAdvisor(logger)
