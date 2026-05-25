#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
自动化ML流水线模块
端到端自动化训练和部署
"""

from yolov8.utils.common.standardized_logger import get_logger
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from enum import Enum


class PipelineStage(Enum):
    """流水线阶段"""

    DATA_PREPARATION = "data_preparation"
    TRAINING = "training"
    EVALUATION = "evaluation"
    OPTIMIZATION = "optimization"
    DEPLOYMENT = "deployment"


@dataclass
class PipelineConfig:
    """流水线配置"""

    stages: List[PipelineStage]
    auto_deploy: bool = True
    stop_on_error: bool = True


class AutoMLPipeline:
    """
    自动化ML流水线
    """

    def __init__(self, logger=None):
        self.logger = logger or get_logger(__name__)
        self._total_pipelines = 0
        self._successful_pipelines = 0

    def run_pipeline(self, config: PipelineConfig) -> bool:
        """运行完整流水线"""
        try:
            self.logger.info("开始自动化ML流水线...")

            for stage in config.stages:
                self.logger.info(f"执行阶段: {stage.value}")

                if stage == PipelineStage.DATA_PREPARATION:
                    self._prepare_data()
                elif stage == PipelineStage.TRAINING:
                    self._train_model()
                elif stage == PipelineStage.EVALUATION:
                    self._evaluate_model()
                elif stage == PipelineStage.OPTIMIZATION:
                    self._optimize_model()
                elif stage == PipelineStage.DEPLOYMENT:
                    if config.auto_deploy:
                        self._deploy_model()

            self._total_pipelines += 1
            self._successful_pipelines += 1
            self.logger.info("自动化ML流水线完成")
            return True

        except Exception as e:
            self.logger.error(f"自动化ML流水线失败: {e}")
            self._total_pipelines += 1
            return False

    def _prepare_data(self):
        """准备数据"""
        from yolov8.core.workflow import AutoWorkflow

        workflow = AutoWorkflow()
        workflow.run_data_preparation()

    def _train_model(self):
        """训练模型"""
        from yolov8.core.train import main as train_main

        train_main()

    def _evaluate_model(self):
        """评估模型"""
        try:
            from yolov8.core.evaluator import ModelEvaluator
            from yolov8.utils.config_validator import load_config
            from yolov8.utils.dataset_registry import resolve_active_dataset_config

            config = load_config()
            evaluator = ModelEvaluator(config)

            model_path = config.get("model.paths.val", default=config.get("model.path", default=None))
            data_config = resolve_active_dataset_config(config=config) or config.get("paths.data_config", default="")
            if not data_config:
                raise ValueError("未配置评估数据集，请先注册并设为默认，或传入 data.yaml。")

            evaluator.evaluate_model(model_path=model_path, data_config=data_config)
            self.logger.info("模型评估完成")
        except Exception as e:
            self.logger.error(f"模型评估失败: {e}")
            raise

    def _optimize_model(self):
        """优化模型"""
        try:
            from yolov8.optimization.optimizer import ModelOptimizer
            from yolov8.utils.config_validator import load_config

            config = load_config()
            model_path = config.get("model.paths.predict", default=config.get("model.path", default=None))

            optimizer = ModelOptimizer(model_path, logger=self.logger)

            # 执行优化
            export_format = config.get("optimization.export_format", default="onnx")
            optimizer.export_model(export_format=export_format)

            self.logger.info("模型优化完成")
        except Exception as e:
            self.logger.error(f"模型优化失败: {e}")
            raise

    def _deploy_model(self):
        """部署模型"""
        try:
            from yolov8.deployment.deployer import UnifiedEdgeDeployer
            from yolov8.utils.config_validator import load_config

            config = load_config()
            deployer = UnifiedEdgeDeployer(config_path=getattr(config, "config_path", "config.yaml"), auto_detect=True, validate_config=True)

            deployer.deploy()
            self.logger.info("模型部署完成")
        except Exception as e:
            self.logger.error(f"模型部署失败: {e}")
            raise


def create_auto_ml_pipeline(logger=None) -> AutoMLPipeline:
    """创建自动化ML流水线实例"""
    return AutoMLPipeline(logger=logger)
