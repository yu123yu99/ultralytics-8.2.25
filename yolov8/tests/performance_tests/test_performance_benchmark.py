#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
性能基准测试
测试关键功能的性能
"""
import unittest
import time
import sys
from pathlib import Path
import logging

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent.parent))


class TestPerformanceBenchmark(unittest.TestCase):
    """性能基准测试类"""
    
    def setUp(self):
        """测试前准备"""
        self.logger = logging.getLogger('test')
        self.logger.setLevel(logging.INFO)
    
    def test_config_manager_performance(self):
        """测试配置管理器性能"""
        from yolov8.utils.config import ConfigManager
        
        config = ConfigManager()
        
        # 测试大量读取操作
        start_time = time.time()
        for i in range(1000):
            _ = config.get('model.type', default='yolov8n.pt')
        elapsed = time.time() - start_time
        
        # 应该在合理时间内完成（<1秒）
        self.assertLess(elapsed, 1.0, f"配置读取太慢: {elapsed:.3f}秒")
        self.logger.info(f"配置管理器性能: {elapsed*1000:.2f}ms (1000次读取)")
    
    def test_file_utils_performance(self):
        """测试文件工具性能"""
        from yolov8.utils.common.file import ensure_file_exists, validate_model_path
        import tempfile
        import os
        
        # 创建临时文件
        temp_file = tempfile.NamedTemporaryFile(delete=False)
        temp_file.write(b'test content')
        temp_file.close()
        
        try:
            # 测试文件存在检查性能
            start_time = time.time()
            for _ in range(1000):
                ensure_file_exists(temp_file.name, raise_error=False)
            elapsed = time.time() - start_time
            
            self.assertLess(elapsed, 1.0, f"文件检查太慢: {elapsed:.3f}秒")
            self.logger.info(f"文件工具性能: {elapsed*1000:.2f}ms (1000次检查)")
        finally:
            os.unlink(temp_file.name)
    
    def test_device_detector_performance(self):
        """测试设备检测性能"""
        try:
            from yolov8.utils.device import DeviceDetector
            
            detector = DeviceDetector(self.logger)
            
            start_time = time.time()
            device_type = detector.detect()
            elapsed = time.time() - start_time
            
            # 设备检测应该在合理时间内完成（<5秒）
            self.assertLess(elapsed, 5.0, f"设备检测太慢: {elapsed:.3f}秒")
            self.logger.info(f"设备检测性能: {elapsed*1000:.2f}ms")
            self.assertIsNotNone(device_type)
        except ImportError:
            self.skipTest("设备检测模块不可用")


if __name__ == '__main__':
    unittest.main()
