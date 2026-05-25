#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
路径管理器单元测试
测试路径管理功能
"""
import unittest
import os
import tempfile
import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from yolov8.utils.common.path import PathHelper
from yolov8.utils.common.env_config import ConfigManager


class TestPathHelper(unittest.TestCase):
    """路径管理器测试类"""
    
    def setUp(self):
        """测试前准备"""
        # 创建临时配置文件
        self.temp_dir = tempfile.mkdtemp()
        self.config_file = (Path(self.temp_dir) / 'test_config.yaml')
        
        # 创建测试配置
        import yaml
        test_config = {
            'model': {
                'output_dir': 'runs/detect/train'
            }
        }
        
        with open(self.config_file, 'w', encoding='utf-8') as f:
            yaml.dump(test_config, f, allow_unicode=True)
        
        self.config = ConfigManager(self.config_file)
        self.path_helper = PathHelper(self.config)
    
    def tearDown(self):
        """测试后清理"""
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def test_path_helper_initialization(self):
        """测试路径管理器初始化"""
        self.assertIsNotNone(self.path_helper)
        self.assertIsNotNone(self.path_helper.config)
    
    def test_resolve_model_path(self):
        """测试解析模型路径"""
        # 测试相对路径
        path = self.path_helper.resolve_model_path('yolov8n.pt')
        self.assertIsInstance(path, Path)
        
        # 测试绝对路径
        abs_path = Path(self.temp_dir) / 'model.pt'
        resolved = self.path_helper.resolve_model_path(str(abs_path))
        self.assertEqual(resolved, abs_path)
    
    def test_resolve_output_path(self):
        """测试解析输出路径"""
        path = self.path_helper.resolve_output_path('test_output')
        self.assertIsInstance(path, Path)
    
    def test_resolve_data_path(self):
        """测试解析数据路径"""
        path = self.path_helper.resolve_data_path('data/images')
        self.assertIsInstance(path, Path)
    
    def test_create_directories(self):
        """测试创建目录"""
        test_dir = Path(self.temp_dir) / 'test_dir'
        self.path_helper.ensure_directory_exists(test_dir)
        self.assertTrue(test_dir.exists())


if __name__ == '__main__':
    unittest.main()
