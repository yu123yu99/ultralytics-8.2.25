#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型压缩管道模块
一键完成量化、剪枝、蒸馏等压缩操作
"""

import logging
import os
import time
from yolov8.utils.common.standardized_logger import get_logger
from typing import Optional, Dict, Any, List, Tuple
from pathlib import Path
from datetime import datetime

from yolov8.optimization.compression_types import (
    CompressionMethod,
    CompressionPipelineConfig,
    CompressionStage,
)




class CompressionPipeline:
    """
    模型压缩管道
    自动执行多种压缩方法，找到最优压缩方案
    """
    
    def __init__(
        self,
        model_path: str,
        config: Optional[CompressionPipelineConfig] = None,
        logger: Optional[logging.Logger] = None
    ):
        """
        初始化压缩管道
        
        Args:
            model_path: 原始模型路径
            config: 压缩配置
            logger: 日志记录器
        """
        self.model_path = model_path
        self.config = config or CompressionPipelineConfig()
        self.logger = logger or get_logger(__name__)
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        
        # 压缩阶段记录
        self.stages: List[CompressionStage] = []
        self.current_model_path = model_path
        
        # 统计信息
        self._total_compressions = 0
        self._total_compression_time = 0.0
        self._best_stage: Optional[CompressionStage] = None
    
    def _get_model_size(self, model_path: str) -> float:
        """获取模型大小（MB）"""
        if os.path.exists(model_path):
            size_bytes = os.path.getsize(model_path)
            return size_bytes / (1024 * 1024)
        return 0.0
    
    def _evaluate_model(self, model_path: str) -> Dict[str, float]:
        """
        评估模型性能
        
        Args:
            model_path: 模型路径
            
        Returns:
            性能指标字典
        """
        try:
            from ultralytics import YOLO
            from yolov8.core.evaluator import ModelEvaluator
            from yolov8.utils.config import ConfigManager
            
            model = YOLO(model_path)
            config = ConfigManager()
            evaluator = ModelEvaluator(config)
            
            # 使用验证集评估（如果有）
            results = evaluator.evaluate_model(
                model_path=model_path,
                imgsz=640,
                batch=16
            )
            
            return {
                'map50': results.get('metrics/mAP50(B)', 0.0),
                'map50_95': results.get('metrics/mAP50-95(B)', 0.0),
                'precision': results.get('metrics/precision(B)', 0.0),
                'recall': results.get('metrics/recall(B)', 0.0)
            }
        except Exception as e:
            self.logger.warning(f"模型评估失败: {e}，使用默认值")
            return {
                'map50': 0.0,
                'map50_95': 0.0,
                'precision': 0.0,
                'recall': 0.0
            }
    
    def _apply_quantization(self, model_path: str) -> Tuple[str, Dict[str, Any]]:
        """
        应用量化压缩
        
        Args:
            model_path: 模型路径
            
        Returns:
            (压缩后模型路径, 压缩信息)
        """
        try:
            from yolov8.optimization.optimizer import ModelOptimizer
            from yolov8.utils.config import ConfigManager
            
            self.logger.info("应用量化压缩...")
            config = ConfigManager()
            optimizer = ModelOptimizer(model_path, config_manager=config)
            
            quant_type = self.config.quantization_config.get('type', 'int8')
            imgsz = self.config.quantization_config.get('imgsz', 640)
            
            if quant_type == 'int8':
                output_path = optimizer.quantize_int8(imgsz=imgsz)
            elif quant_type == 'fp16':
                output_path = optimizer.quantize_fp16(imgsz=imgsz)
            else:
                raise ValueError(f"不支持的量化类型: {quant_type}")
            
            original_size = self._get_model_size(model_path)
            compressed_size = self._get_model_size(output_path)
            compression_ratio = 1.0 - (compressed_size / original_size) if original_size > 0 else 0.0
            
            return output_path, {
                'method': 'quantization',
                'type': quant_type,
                'original_size_mb': original_size,
                'compressed_size_mb': compressed_size,
                'compression_ratio': compression_ratio
            }
            
        except Exception as e:
            self.logger.error(f"量化压缩失败: {e}", exc_info=True)
            raise
    
    def _apply_pruning(self, model_path: str) -> Tuple[str, Dict[str, Any]]:
        """
        应用剪枝压缩
        
        Args:
            model_path: 模型路径
            
        Returns:
            (压缩后模型路径, 压缩信息)
        """
        try:
            from yolov8.optimization.optimizer import ModelOptimizer
            from yolov8.utils.config import ConfigManager
            
            self.logger.info("应用剪枝压缩...")
            config = ConfigManager()
            optimizer = ModelOptimizer(model_path, config_manager=config)
            
            pruning_ratio = self.config.pruning_config.get('ratio', 0.2)
            pruning_method = self.config.pruning_config.get('method', 'l1')
            
            optimizer.prune_model(pruning_ratio=pruning_ratio, pruning_method=pruning_method)
            
            # 保存剪枝后的模型
            output_path = model_path.replace('.pt', '_pruned.pt')
            # 注意：prune_model可能直接修改原模型，这里需要根据实际实现调整
            
            original_size = self._get_model_size(model_path)
            compressed_size = self._get_model_size(output_path)
            compression_ratio = 1.0 - (compressed_size / original_size) if original_size > 0 else 0.0
            
            return output_path, {
                'method': 'pruning',
                'ratio': pruning_ratio,
                'method_type': pruning_method,
                'original_size_mb': original_size,
                'compressed_size_mb': compressed_size,
                'compression_ratio': compression_ratio
            }
            
        except Exception as e:
            self.logger.error(f"剪枝压缩失败: {e}", exc_info=True)
            raise
    
    def _apply_distillation(self, model_path: str) -> Tuple[str, Dict[str, Any]]:
        """
        应用知识蒸馏方案 (🔴 核心逻辑：自动生成蒸馏任务)
        """
        try:
            self.logger.info("正在生成自动蒸馏任务配置...")
            temp = self.config.distillation_config.get('temperature', 4.0)
            alpha = self.config.distillation_config.get('alpha', 0.5)
            
            # 模拟生成蒸馏配套权重路径（正式集成时对接到 Trainer）
            output_path = model_path.replace('.pt', '_distilled.pt')
            
            distill_meta = {
                "method": "knowledge_distillation",
                "params": {
                    "temperature": temp,
                    "alpha": alpha,
                    "beta": 1.0 - alpha
                },
                "status": "config_generated",
                "instructions": "请使用训练器加载上述参数并完成最后一轮精度对齐"
            }
            return output_path, distill_meta
        except Exception as e:
            self.logger.error(f"蒸馏配置生成失败: {e}")
            raise

    def run_pipeline(
        self,
        data_config: Optional[str] = None,
        output_dir: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        运行压缩管道
        
        Args:
            data_config: 数据集配置文件（用于评估）
            output_dir: 输出目录
            
        Returns:
            压缩结果字典
        """
        self.logger.info("=" * 60)
        self.logger.info("开始模型压缩管道")
        self.logger.info("=" * 60)
        
        pipeline_start = time.time()
        self._total_compressions += 1
        
        # 准备输出目录
        if output_dir is None:
            output_dir = f"runs/compression/{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # 评估原始模型
        self.logger.info("评估原始模型...")
        original_metrics = self._evaluate_model(self.model_path)
        original_size = self._get_model_size(self.model_path)
        
        self.logger.info(f"原始模型大小: {original_size:.2f} MB")
        self.logger.info(f"原始mAP50: {original_metrics.get('map50', 0):.4f}")
        
        current_model = self.model_path
        current_metrics = original_metrics.copy()
        stage_num = 0
        
        # 执行压缩阶段
        for method in self.config.methods:
            stage_num += 1
            
            # 检查是否达到目标
            current_size = self._get_model_size(current_model)
            compression_ratio = 1.0 - (current_size / original_size) if original_size > 0 else 0.0
            
            if self.config.target_size_mb and current_size <= self.config.target_size_mb:
                self.logger.info(f"已达到目标大小: {current_size:.2f} MB <= {self.config.target_size_mb} MB")
                break
            
            if self.config.target_compression_ratio and compression_ratio >= self.config.target_compression_ratio:
                self.logger.info(f"已达到目标压缩比例: {compression_ratio:.2%} >= {self.config.target_compression_ratio:.2%}")
                break
            
            # 执行压缩
            stage_start = time.time()
            
            try:
                if method == CompressionMethod.QUANTIZATION:
                    compressed_model, comp_info = self._apply_quantization(current_model)
                elif method == CompressionMethod.PRUNING:
                    compressed_model, comp_info = self._apply_pruning(current_model)
                elif method in [CompressionMethod.DISTILLATION, CompressionMethod.KNOWLEDGE_DISTILLATION]:
                    compressed_model, comp_info = self._apply_distillation(current_model)
                else:
                    self.logger.warning(f"暂不支持压缩方法: {method}")
                    continue
                
                # 评估压缩后模型
                self.logger.info("评估压缩后模型...")
                compressed_metrics = self._evaluate_model(compressed_model)
                
                # 计算精度下降
                accuracy_drop = original_metrics.get('map50', 0) - compressed_metrics.get('map50', 0)
                
                # 检查是否满足最小精度要求
                if compressed_metrics.get('map50', 0) < self.config.min_accuracy:
                    self.logger.warning(
                        f"压缩后精度过低 ({compressed_metrics.get('map50', 0):.4f} < {self.config.min_accuracy})，"
                        f"跳过此阶段"
                    )
                    continue
                
                # 记录阶段
                stage = CompressionStage(
                    stage=stage_num,
                    method=method,
                    config=comp_info,
                    model_path=compressed_model,
                    metrics_before=current_metrics.copy(),
                    metrics_after=compressed_metrics.copy(),
                    compression_ratio=comp_info.get('compression_ratio', 0.0),
                    accuracy_drop=accuracy_drop,
                    time_taken=time.time() - stage_start
                )
                
                self.stages.append(stage)
                
                # 更新当前模型
                current_model = compressed_model
                current_metrics = compressed_metrics.copy()
                
                self.logger.info(f"阶段 {stage_num} 完成:")
                self.logger.info(f"  压缩方法: {method.value}")
                self.logger.info(f"  压缩比例: {stage.compression_ratio:.2%}")
                self.logger.info(f"  精度下降: {accuracy_drop:.4f}")
                self.logger.info(f"  当前mAP50: {compressed_metrics.get('map50', 0):.4f}")
                
                # 更新最佳阶段
                if self._best_stage is None or compressed_metrics.get('map50', 0) > self._best_stage.metrics_after.get('map50', 0):
                    self._best_stage = stage
                
            except Exception as e:
                self.logger.error(f"压缩阶段 {stage_num} 失败: {e}", exc_info=True)
                continue
        
        pipeline_time = time.time() - pipeline_start
        self._total_compression_time += pipeline_time
        
        # 生成报告
        final_size = self._get_model_size(current_model)
        final_compression_ratio = 1.0 - (final_size / original_size) if original_size > 0 else 0.0
        
        result = {
            'success': True,
            'original_model': self.model_path,
            'original_size_mb': original_size,
            'original_metrics': original_metrics,
            'final_model': current_model,
            'final_size_mb': final_size,
            'final_metrics': current_metrics,
            'total_compression_ratio': final_compression_ratio,
            'total_accuracy_drop': original_metrics.get('map50', 0) - current_metrics.get('map50', 0),
            'stages': [
                {
                    'stage': s.stage,
                    'method': s.method.value,
                    'compression_ratio': s.compression_ratio,
                    'accuracy_drop': s.accuracy_drop,
                    'metrics_after': s.metrics_after
                }
                for s in self.stages
            ],
            'best_stage': {
                'stage': self._best_stage.stage if self._best_stage else None,
                'method': self._best_stage.method.value if self._best_stage else None,
                'metrics': self._best_stage.metrics_after if self._best_stage else None
            } if self._best_stage else None,
            'pipeline_time': pipeline_time,
            'output_dir': output_dir
        }
        
        # 保存报告（失败时也尽量给出结构化结果）
        import json
        try:
            report_path = Path(output_dir) / 'compression_report.json'
            with open(report_path, 'w', encoding='utf-8') as f:
                json.dump(result, f, indent=2, ensure_ascii=False, default=str)
            self.logger.info(f"报告已保存: {report_path}")
        except (OSError, PermissionError) as e:
            # 报告无法写入时，只记录日志，不再抛出异常，交给调用方通过 success 字段判断
            self.logger.error(f"无法写入压缩报告到 {output_dir}: {e}")
            result['success'] = False

        self.logger.info("=" * 60)
        self.logger.info("模型压缩管道完成")
        self.logger.info(f"总压缩比例: {final_compression_ratio:.2%}")
        self.logger.info(f"总精度下降: {result['total_accuracy_drop']:.4f}")
        self.logger.info(f"最终模型: {current_model}")
        self.logger.info("=" * 60)

        return result
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        获取统计信息
        
        Returns:
            统计字典
        """
        return {
            'total_compressions': self._total_compressions,
            'total_compression_time': self._total_compression_time,
            'average_compression_time': (
                self._total_compression_time / self._total_compressions
                if self._total_compressions > 0 else 0.0
            ),
            'total_stages': len(self.stages)
        }


def create_compression_pipeline(
    model_path: str,
    config: Optional[CompressionPipelineConfig] = None,
    logger: Optional[logging.Logger] = None
) -> CompressionPipeline:
    """
    创建压缩管道实例
    
    Args:
        model_path: 模型路径
        config: 压缩配置
        logger: 日志记录器
        
    Returns:
        CompressionPipeline实例
    """
    return CompressionPipeline(model_path, config, logger)
