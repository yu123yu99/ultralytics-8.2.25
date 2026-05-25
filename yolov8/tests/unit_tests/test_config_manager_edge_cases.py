#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
配置管理器边界情况测试
测试各种边界情况和异常情况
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


class TestConfigManagerEdgeCases(unittest.TestCase):
    """配置管理器边界情况测试类"""
    
    def setUp(self):
        """测试前准备"""
        self.temp_dir = tempfile.mkdtemp()
    
    def tearDown(self):
        """测试后清理 - 重置 ConfigManager 的单例状态，避免测试间干扰"""
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
        # 重置 ConfigManager 的单例状态
        ConfigManager._instance = None
        ConfigManager._config = None
    
    def test_empty_config_file(self):
        """测试空配置文件"""
        config_file = (Path(self.temp_dir) / 'empty_config.yaml')
        with open(config_file, 'w', encoding='utf-8') as f:
            f.write('')
        
        config = ConfigManager(config_file)
        # 应该能正常初始化，返回默认值
        self.assertEqual(config.get('nonexistent.key', default='default'), 'default')
    
    def test_invalid_yaml_syntax(self):
        """测试无效的YAML语法 - ConfigManager会使用默认配置而不是抛出异常"""
        config_file = (Path(self.temp_dir) / 'invalid.yaml')
        with open(config_file, 'w', encoding='utf-8') as f:
            f.write('invalid: yaml: syntax: [')
        
        # 应该使用默认配置而不是抛出异常
        config = ConfigManager(config_file)
        # 验证是否加载了默认配置
        self.assertEqual(config.get('model.type'), 'yolov8n.pt')
    
    def test_nested_keys_deep(self):
        """测试深层嵌套键"""
        config_file = (Path(self.temp_dir) / 'nested.yaml')
        test_config = {
            'level1': {
                'level2': {
                    'level3': {
                        'level4': {
                            'value': 'deep_value'
                        }
                    }
                }
            }
        }
        with open(config_file, 'w', encoding='utf-8') as f:
            yaml.dump(test_config, f)
        
        config = ConfigManager(config_file)
        self.assertEqual(config.get('level1.level2.level3.level4.value'), 'deep_value')
    
    def test_special_characters_in_keys(self):
        """测试键中的特殊字符 - 注意键中的点会被当作路径分割符处理，需要用列表方式访问"""
        config_file = (Path(self.temp_dir) / 'special.yaml')
        test_config = {
            'key-with-dash': 'value1',
            'key_with_underscore': 'value2',
            'key.with.dot': 'value3'
        }
        with open(config_file, 'w', encoding='utf-8') as f:
            yaml.dump(test_config, f)
        
        config = ConfigManager(config_file)
        self.assertEqual(config.get('key-with-dash'), 'value1')
        self.assertEqual(config.get('key_with_underscore'), 'value2')
        # 键中包含点时，需要使用列表方式访问而不是字符串点路径
        self.assertEqual(config.get(['key.with.dot']), 'value3')
    
    def test_nonexistent_config_file(self):
        """测试不存在的配置文件"""
        nonexistent_file = (Path(self.temp_dir) / 'nonexistent.yaml')
        
        # 应该使用默认配置或抛出异常
        try:
            config = ConfigManager(nonexistent_file)
            # 如果能初始化，应该返回默认值
            self.assertEqual(config.get('any.key', default='default'), 'default')
        except FileNotFoundError:
            # 或者抛出文件不存在异常
            pass
    
    def test_unicode_in_values(self):
        """测试Unicode值"""
        config_file = (Path(self.temp_dir) / 'unicode.yaml')
        test_config = {
            'chinese': '中文测试',
            'emoji': '😀🎉🚀',
            'special': '特殊字符: !@#$%^&*()'
        }
        with open(config_file, 'w', encoding='utf-8') as f:
            yaml.dump(test_config, f, allow_unicode=True)
        
        config = ConfigManager(config_file)
        self.assertEqual(config.get('chinese'), '中文测试')
        self.assertEqual(config.get('emoji'), '😀🎉🚀')
    
    def test_large_config_file(self):
        """测试大型配置文件"""
        config_file = (Path(self.temp_dir) / 'large.yaml')
        large_config = {}
        for i in range(1000):
            large_config[f'key_{i}'] = f'value_{i}'
        
        with open(config_file, 'w', encoding='utf-8') as f:
            yaml.dump(large_config, f)
        
        config = ConfigManager(config_file)
        self.assertEqual(config.get('key_500'), 'value_500')
        self.assertEqual(config.get('key_999'), 'value_999')
    
    def test_get_with_list_keys(self):
        """测试使用列表作为键路径"""
        config_file = (Path(self.temp_dir) / 'list_keys.yaml')
        test_config = {
            'level1': {
                'level2': 'value'
            }
        }
        with open(config_file, 'w', encoding='utf-8') as f:
            yaml.dump(test_config, f)
        
        config = ConfigManager(config_file)
        # 使用列表作为键路径
        self.assertEqual(config.get(['level1', 'level2']), 'value')
    
    def test_set_nonexistent_nested_key(self):
        """测试设置不存在的嵌套键"""
        config_file = (Path(self.temp_dir) / 'set_nested.yaml')
        test_config = {}
        with open(config_file, 'w', encoding='utf-8') as f:
            yaml.dump(test_config, f)
        
        config = ConfigManager(config_file)
        config.set('new.level1.level2', 'new_value')
        self.assertEqual(config.get('new.level1.level2'), 'new_value')
    
    def test_cache_invalidation(self):
        """测试缓存失效"""
        config_file = (Path(self.temp_dir) / 'cache.yaml')
        test_config = {'value': 'original'}
        with open(config_file, 'w', encoding='utf-8') as f:
            yaml.dump(test_config, f)
        
        config = ConfigManager(config_file)
        original = config.get('value')
        config.set('value', 'updated')
        updated = config.get('value')
        
        # 缓存应该被更新
        self.assertNotEqual(original, updated)
        self.assertEqual(updated, 'updated')


if __name__ == '__main__':
    unittest.main()
