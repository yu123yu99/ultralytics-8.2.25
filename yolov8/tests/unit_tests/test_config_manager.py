#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
配置管理器单元测试
测试配置的加载、读取、设置等功能
"""
import unittest
import os
import tempfile
import yaml
from pathlib import Path
import sys

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from yolov8.utils.common.env_config import ConfigManager


class TestConfigManager(unittest.TestCase):
    """配置管理器测试类"""
    
    def setUp(self):
        """测试前准备"""
        # 创建临时配置文件
        self.temp_dir = tempfile.mkdtemp()
        self.config_file = (Path(self.temp_dir) / 'test_config.yaml')
        
        # 写入测试配置
        test_config = {
            'model': {
                'type': 'yolov8n.pt',
                'output_dir': 'runs/detect/train'
            },
            'training': {
                'epochs': 200,  # 修改为200以匹配默认配置
                'batch': 16
            },
            'edge': {
                'auto_detect': True,
                'device_type': 'auto'
            }
        }
        
        with open(self.config_file, 'w', encoding='utf-8') as f:
            yaml.dump(test_config, f, allow_unicode=True)
        
        # 强制重置并初始化为测试配置，防止加载项目根目录的 config.yaml
        ConfigManager._instance = None
        ConfigManager._config = None
        self.config = ConfigManager(self.config_file)
    
    def tearDown(self):
        """测试后清理 - 重置 ConfigManager 的单例状态，避免测试间干扰"""
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
        # 重置 ConfigManager 的单例状态
        ConfigManager._instance = None
        ConfigManager._config = None
    
    def test_config_loading(self):
        """测试配置加载"""
        self.assertIsNotNone(self.config)
        self.assertEqual(self.config.get('model.type'), 'yolov8n.pt')
    
    def test_config_get(self):
        """测试配置读取"""
        config = self.config
        
        # 测试基本读取
        self.assertEqual(config.get('model.type'), 'yolov8n.pt')
        self.assertEqual(config.get('training.epochs'), 200)  # 匹配测试配置中的值
        
        # 测试默认值
        self.assertEqual(config.get('nonexistent.key', default='default_value'), 'default_value')
    
    def test_config_set(self):
        """测试配置设置"""
        config = self.config
        
        # 设置新值制造
        config.set('test.key', 'test_value')
        self.assertEqual(config.get('test.key'), 'test_value')
        
        # 修改现有值
        config.set('model.type', 'yolov8s.pt')
        self.assertEqual(config.get('model.type'), 'yolov8s.pt')
    
    def test_config_cache(self):
        """测试配置缓存"""
        config = self.config
        
        # 第一次读取
        value1 = config.get('model.type')
        # 第二次读取（应该使用缓存）
        value2 = config.get('model.type')
        
        self.assertEqual(value1, value2)
    
    def test_edge_auto_detect(self):
        """测试edge.auto_detect配置"""
        config = self.config
        
        auto_detect = config.get('edge.auto_detect', default=False)
        self.assertTrue(auto_detect)
        
        device_type = config.get('edge.device_type', default='cpu')
        self.assertEqual(device_type, 'auto')


if __name__ == '__main__':
    unittest.main()
