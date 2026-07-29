#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CompressionPipeline 轻量集成测试（smoke）
目标：验证管道可构造、可运行到关键分支；不依赖 ultralytics/真实模型评估。
"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


class TestCompressionPipelineSmoke(unittest.TestCase):
    def test_run_pipeline_with_mocked_steps(self):
        from yolov8.optimization.compression_pipeline import CompressionPipeline

        with tempfile.TemporaryDirectory() as d:
            model_path = Path(d) / "dummy.pt"
            # 创建一个占位模型文件（只满足“存在性”）
            with open(model_path, "wb") as f:
                f.write(b"0")

            pipeline = CompressionPipeline(model_path=model_path)

            # mock 评估与压缩步骤，避免外部依赖
            with (
                patch.object(
                    pipeline,
                    "_evaluate_model",
                    return_value={
                        "map50": 0.8,
                        "map50_95": 0.6,
                        "precision": 0.9,
                        "recall": 0.7,
                    },
                ),
                patch.object(
                    pipeline,
                    "_apply_quantization",
                    return_value=(model_path, {"compression_ratio": 0.1}),
                ),
                patch.object(
                    pipeline,
                    "_apply_pruning",
                    return_value=(model_path, {"compression_ratio": 0.2}),
                ),
            ):
                result = pipeline.run_pipeline(output_dir=d)

            self.assertIsInstance(result, dict)
            self.assertIn("success", result)


if __name__ == "__main__":
    unittest.main()
