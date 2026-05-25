#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AutoMLPipeline 轻量集成测试（smoke）
目标：验证流水线在 mock 环境下可按阶段调用，不跑真实训练/部署。
"""

import unittest
from unittest.mock import patch


class TestAutoMLPipelineSmoke(unittest.TestCase):
    def test_pipeline_calls_selected_stages(self):
        from yolov8.utils.auto_ml_pipeline import AutoMLPipeline, PipelineConfig, PipelineStage

        pipeline = AutoMLPipeline()

        with patch.object(pipeline, "_prepare_data") as p_data, \
             patch.object(pipeline, "_train_model") as p_train, \
             patch.object(pipeline, "_evaluate_model") as p_eval, \
             patch.object(pipeline, "_optimize_model") as p_opt, \
             patch.object(pipeline, "_deploy_model") as p_deploy:
            cfg = PipelineConfig(
                stages=[PipelineStage.DATA_PREPARATION, PipelineStage.TRAINING, PipelineStage.DEPLOYMENT],
                auto_deploy=True,
                stop_on_error=True,
            )
            ok = pipeline.run_pipeline(cfg)

            self.assertTrue(ok)
            p_data.assert_called_once()
            p_train.assert_called_once()
            p_eval.assert_not_called()
            p_opt.assert_not_called()
            p_deploy.assert_called_once()


if __name__ == "__main__":
    unittest.main()

