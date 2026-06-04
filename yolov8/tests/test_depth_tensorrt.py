#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for DepthEstimator TensorRT backend execution and auto-fallback."""

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from yolov8.vision.depth_learning.depth_estimator import DepthEstimator


class TestDepthTensorRTBackend(unittest.TestCase):
    def setUp(self):
        # 重置单例状态
        DepthEstimator._global_model = None
        DepthEstimator._global_transform = None
        DepthEstimator._global_ort_sess = None
        DepthEstimator._global_model_name = None
        DepthEstimator._global_backend = "torch"

    def test_tensorrt_fallback_when_file_missing(self):
        # 1. 模拟没有 engine 文件的情况
        mock_cfg = MagicMock()
        params = {
            "vision.depth.model": "midas",
            "vision.depth.model_path": "non_existent_path.engine",
            "vision.depth.device": "cpu",
            "vision.depth.output_scale": 1.0,
        }
        mock_cfg.get.side_effect = lambda key, default=None: params.get(key, default)

        estimator = DepthEstimator(mock_cfg)
        
        # 拦截 onnx 加载，使其在没有文件时做 fallback
        with patch.object(estimator, "_load_onnx") as mock_load_onnx:
            estimator._load_tensorrt()
            # 应该捕获异常并降级加载 onnx
            mock_load_onnx.assert_called_once()

    @patch("pathlib.Path.exists")
    def test_tensorrt_mock_load_and_run(self, mock_exists):
        # 模拟文件存在
        mock_exists.return_value = True

        mock_cfg = MagicMock()
        params = {
            "vision.depth.model": "midas",
            "vision.depth.model_path": "dummy.engine",
            "vision.depth.device": "cuda",
            "vision.depth.output_scale": 1.0,
        }
        mock_cfg.get.side_effect = lambda key, default=None: params.get(key, default)

        estimator = DepthEstimator(mock_cfg)

        # 模拟 tensorrt 包和 runtime/context
        mock_trt = MagicMock()
        mock_runtime = MagicMock()
        mock_engine = MagicMock()
        mock_context = MagicMock()

        mock_trt.Runtime.return_value = mock_runtime
        mock_runtime.deserialize_cuda_engine.return_value = mock_engine
        mock_engine.create_execution_context.return_value = mock_context
        mock_engine.get_binding_shape.return_value = (1, 384, 384)

        # 模拟 open 文件
        builtins_open = "builtins.open"

        # 模拟 PyTorch Transform 加载
        mock_transform = MagicMock(return_value=torch.zeros(3, 384, 384))
        mock_transforms_module = MagicMock()
        mock_transforms_module.small_transform = mock_transform

        with patch.dict("sys.modules", {"tensorrt": mock_trt}), \
             patch(builtins_open, unittest.mock.mock_open(read_data=b"dummy_engine_bytes")), \
             patch("torch.hub.load", return_value=mock_transforms_module):
             
            estimator._load_tensorrt()
            
            # 验证加载成功并切换为 engine 后端
            self.assertEqual(DepthEstimator._global_backend, "engine")
            self.assertEqual(DepthEstimator._global_model, estimator)

            # 模拟执行推理
            dummy_image = np.zeros((384, 384, 3), dtype=np.uint8)
            
            # 我们拦截 cv2.cvtColor 以免出错
            with patch("cv2.cvtColor", return_value=dummy_image):
                depth_map = estimator.estimate(dummy_image)
                
                # 检查是否成功调用了 context.execute_v2
                mock_context.execute_v2.assert_called_once()
                # 深度图大小应与原图一致
                self.assertEqual(depth_map.shape, (384, 384))


if __name__ == "__main__":
    unittest.main()
