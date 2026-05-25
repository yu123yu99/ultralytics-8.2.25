#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AutoMLPipeline 失败场景与健壮性扩展测试
目标：
- 验证当某个阶段抛出异常时，run_pipeline 会返回 False；
- 确认在阶段失败后不会继续执行后续阶段。
"""

import unittest
from unittest.mock import patch


class TestAutoMLPipelineFailureScenarios(unittest.TestCase):
    def test_pipeline_returns_false_and_stops_after_stage_error(self):
        """当训练阶段抛出异常时，流水线应返回 False 且不再执行部署阶段。"""
        from yolov8.utils.auto_ml_pipeline import AutoMLPipeline, PipelineConfig, PipelineStage

        pipeline = AutoMLPipeline()

        with patch.object(pipeline, "_prepare_data") as p_data, \
             patch.object(pipeline, "_train_model", side_effect=RuntimeError("boom")) as p_train, \
             patch.object(pipeline, "_evaluate_model") as p_eval, \
             patch.object(pipeline, "_optimize_model") as p_opt, \
             patch.object(pipeline, "_deploy_model") as p_deploy:
            cfg = PipelineConfig(
                stages=[PipelineStage.DATA_PREPARATION, PipelineStage.TRAINING, PipelineStage.DEPLOYMENT],
                auto_deploy=True,
                stop_on_error=True,
            )
            ok = pipeline.run_pipeline(cfg)

            self.assertFalse(ok)
            p_data.assert_called_once()
            p_train.assert_called_once()
            # 出错后不应再执行后续阶段
            p_eval.assert_not_called()
            p_opt.assert_not_called()
            p_deploy.assert_not_called()

    def test_missing_config_causes_pipeline_failure(self):
        """当底层配置加载失败时，流水线应返回 False 而不是直接抛栈。"""
        from yolov8.utils.auto_ml_pipeline import AutoMLPipeline, PipelineConfig, PipelineStage

        pipeline = AutoMLPipeline()

        # 只覆盖会访问配置的阶段，模拟 load_config 抛异常
        with patch.object(pipeline, "_prepare_data") as p_data, \
             patch.object(pipeline, "_train_model") as p_train, \
             patch.object(pipeline, "_evaluate_model", side_effect=RuntimeError("config error")) as p_eval, \
             patch.object(pipeline, "_optimize_model") as p_opt, \
             patch.object(pipeline, "_deploy_model") as p_deploy:
            cfg = PipelineConfig(
                stages=[PipelineStage.DATA_PREPARATION, PipelineStage.TRAINING, PipelineStage.EVALUATION],
                auto_deploy=False,
                stop_on_error=True,
            )
            ok = pipeline.run_pipeline(cfg)

            self.assertFalse(ok)
            p_data.assert_called_once()
            p_train.assert_called_once()
            p_eval.assert_called_once()
            # 评估阶段失败后不应继续执行优化/部署
            p_opt.assert_not_called()
            p_deploy.assert_not_called()


if __name__ == "__main__":
    unittest.main()

