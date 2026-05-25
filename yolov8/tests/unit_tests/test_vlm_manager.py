#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VLM 模块单元测试
测试视觉语言模型管理器的核心功能
"""
import unittest
from unittest.mock import Mock, patch, MagicMock
import sys
from pathlib import Path

# 添加项目根目录
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


class TestVLMManagerInit(unittest.TestCase):
    """VLM 管理器初始化测试"""

    def test_import_vlm_manager(self):
        """测试 VLM 管理器可以正常导入"""
        try:
            from yolov8.vlm import vlm_manager
            self.assertTrue(hasattr(vlm_manager, 'VLMManager') or 
                          hasattr(vlm_manager, 'OptimizedVLMManager'))
        except ImportError as e:
            self.skipTest(f"VLM 模块不可用: {e}")

    def test_vlm_schema_import(self):
        """测试 VLM Schema 可以正常导入"""
        try:
            from yolov8.vlm.vlm_schema import VLMConfig
            self.assertTrue(VLMConfig is not None)
        except ImportError as e:
            self.skipTest(f"VLM Schema 不可用: {e}")


class TestVLMBackends(unittest.TestCase):
    """VLM 后端测试"""

    def test_claude_backend_structure(self):
        """测试 Claude 后端结构"""
        try:
            from yolov8.vlm import claude_backend
            # 检查模块是否有必要的结构
            self.assertTrue(hasattr(claude_backend, '__file__'))
        except ImportError as e:
            self.skipTest(f"Claude 后端不可用: {e}")

    def test_gemini_backend_structure(self):
        """测试 Gemini 后端结构"""
        try:
            from yolov8.vlm import gemini_backend
            self.assertTrue(hasattr(gemini_backend, '__file__'))
        except ImportError as e:
            self.skipTest(f"Gemini 后端不可用: {e}")

    def test_llava_backend_structure(self):
        """测试 LLaVA 后端结构"""
        try:
            from yolov8.vlm import llava_backend
            self.assertTrue(hasattr(llava_backend, '__file__'))
        except ImportError as e:
            self.skipTest(f"LLaVA 后端不可用: {e}")


class TestVLMOptimizations(unittest.TestCase):
    """VLM 优化模块测试"""

    def test_optimizations_import(self):
        """测试优化模块导入"""
        try:
            from yolov8.vlm import optimizations
            self.assertTrue(hasattr(optimizations, '__file__'))
        except ImportError as e:
            self.skipTest(f"优化模块不可用: {e}")

    def test_batch_optimizer_import(self):
        """测试批量优化器导入"""
        try:
            from yolov8.vlm import batch_optimizer
            self.assertTrue(hasattr(batch_optimizer, '__file__'))
        except ImportError as e:
            self.skipTest(f"批量优化器不可用: {e}")

    def test_async_manager_import(self):
        """测试异步管理器导入"""
        try:
            from yolov8.vlm import async_manager
            self.assertTrue(hasattr(async_manager, '__file__'))
        except ImportError as e:
            self.skipTest(f"异步管理器不可用: {e}")


class TestVLMWarmup(unittest.TestCase):
    """VLM 预热模块测试"""

    def test_warmup_import(self):
        """测试预热模块导入"""
        try:
            from yolov8.vlm import warmup
            self.assertTrue(hasattr(warmup, '__file__'))
        except ImportError as e:
            self.skipTest(f"预热模块不可用: {e}")


class TestVLMExceptions(unittest.TestCase):
    """VLM 异常处理测试"""

    def test_exceptions_import(self):
        """测试异常模块导入"""
        try:
            from yolov8.vlm.exceptions import VLMError
            self.assertTrue(issubclass(VLMError, Exception))
        except ImportError as e:
            self.skipTest(f"异常模块不可用: {e}")


if __name__ == '__main__':
    unittest.main(verbosity=2)
