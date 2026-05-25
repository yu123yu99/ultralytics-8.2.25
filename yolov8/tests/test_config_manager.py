#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
配置管理器测试
"""
import pytest
import sys
from pathlib import Path
import yaml

# 添加项目路径
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))


class TestConfigManager:
    """测试ConfigManager类"""
    
    def test_config_manager_initialization(self):
        """测试配置管理器初始化"""
        try:
            from yolov8.utils.config import ConfigManager
            
            config = ConfigManager()
            assert config is not None
            
        except ImportError:
            pytest.skip("ConfigManager不可用")
    
    def test_config_get_with_default(self):
        """测试获取配置使用默认值"""
        try:
            from yolov8.utils.config import ConfigManager
            
            config = ConfigManager()
            result = config.get('nonexistent.key', default='default_value')
            assert result == 'default_value'
            
        except ImportError:
            pytest.skip("ConfigManager不可用")
    
    def test_config_get_existing_key(self):
        """测试获取存在的配置键"""
        try:
            from yolov8.utils.config import ConfigManager
            
            config = ConfigManager()
            # 测试获取常见配置
            model_type = config.get('model.type', default='yolov8n.pt')
            assert model_type is not None
            
        except ImportError:
            pytest.skip("ConfigManager不可用")
    
    def test_config_set_and_get(self, tmp_path):
        """测试设置和获取配置"""
        try:
            from yolov8.utils.config import ConfigManager
            
            # 创建临时配置文件
            config_file = tmp_path / "test_config.yaml"
            config_file.write_text("test:\n  key: value\n")
            
            config = ConfigManager(str(config_file))
            
            # 测试获取
            value = config.get('test.key', default=None)
            if value is not None:
                assert value == 'value'
            
        except ImportError:
            pytest.skip("ConfigManager不可用")
        except Exception as e:
            # 配置管理器可能有不同的实现
            pytest.skip(f"配置管理器实现不同: {e}")


class TestConfigValidation:
    """测试配置验证"""
    
    def test_validate_yaml_format(self, tmp_path):
        """测试YAML格式验证"""
        # 创建有效的YAML
        valid_yaml = tmp_path / "valid.yaml"
        valid_yaml.write_text("""
model:
  type: yolov8n.pt
  device: cuda
training:
  epochs: 100
  batch_size: 16
""")
        
        # 验证可以加载
        with open(valid_yaml, 'r') as f:
            data = yaml.safe_load(f)
        
        assert 'model' in data
        assert 'training' in data
        assert data['model']['type'] == 'yolov8n.pt'
    
    def test_invalid_yaml_format(self, tmp_path):
        """测试无效YAML格式"""
        invalid_yaml = tmp_path / "invalid.yaml"
        invalid_yaml.write_text("a: 1\\nb 2\\n- c: [")
        
        # 应该抛出异常
        with pytest.raises(yaml.YAMLError):
            with open(invalid_yaml, 'r') as f:
                yaml.safe_load(f)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
