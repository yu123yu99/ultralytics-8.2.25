#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EnhancedMultiGPUInference 失败场景与环境检测扩展测试
目标：
- 验证在 CUDA 不可用时构造函数会抛出 RuntimeError；
- 验证在未安装 torch 时会记录警告并在构造时抛出 RuntimeError。
"""

import unittest
from unittest.mock import patch


class TestMultiGPUInferenceFailureScenarios(unittest.TestCase):
    def test_init_raises_when_no_cuda(self):
        """CUDA 不可用时，应抛出 RuntimeError。"""
        from yolov8.utils import multi_gpu_inference as m

        with patch.object(m, "TORCH_AVAILABLE", True), \
             patch.object(m.torch.cuda, "is_available", return_value=False):
            with self.assertRaises(RuntimeError):
                m.EnhancedMultiGPUInference(model_path="dummy.pt")

    def test_init_warns_and_raises_when_torch_unavailable(self):
        """未安装 torch 时，应记录警告并在构造函数中抛出 RuntimeError。"""
        from yolov8.utils import multi_gpu_inference as m

        with patch.object(m, "TORCH_AVAILABLE", False), \
             patch.object(m, "get_logger") as mock_get_logger:
            logger = mock_get_logger.return_value
            with self.assertRaises(RuntimeError):
                m.EnhancedMultiGPUInference(model_path="dummy.pt")
            # _detect_gpus 应该至少发出一条关于 PyTorch 未安装的警告
            logger.warning.assert_called()


if __name__ == "__main__":
    unittest.main()

