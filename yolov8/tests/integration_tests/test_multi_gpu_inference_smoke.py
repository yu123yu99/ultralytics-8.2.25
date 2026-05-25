#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EnhancedMultiGPUInference 轻量集成测试（smoke）
目标：验证在“无 CUDA / 无 torch.cuda”环境下能给出明确失败路径（不阻塞、不崩溃）。
"""

import unittest
from unittest.mock import patch


class TestMultiGPUInferenceSmoke(unittest.TestCase):
    def test_init_raises_when_no_cuda(self):
        from yolov8.utils import multi_gpu_inference as m

        with patch.object(m, "TORCH_AVAILABLE", True), \
             patch.object(m.torch.cuda, "is_available", return_value=False):
            with self.assertRaises(RuntimeError):
                m.EnhancedMultiGPUInference(model_path="dummy.pt")


if __name__ == "__main__":
    unittest.main()

