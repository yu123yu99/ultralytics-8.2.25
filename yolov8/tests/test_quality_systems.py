#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
代码质量系统测试
验证错误处理、日志、配置验证和资源管理功能
"""

import pytest
import tempfile
import json
from pathlib import Path
from typing import Tuple, List, Dict, Any, Optional
from unittest.mock import patch, MagicMock

# 导入要测试的模块
from yolov8.utils.common.error_management import (
    EnhancedErrorHandler, ErrorCategory, handle_model_errors
)
from yolov8.utils.common.standardized_logger import get_logger, LogConfig, SensitiveDataFilter
from yolov8.utils.config_validator import ConfigValidator, SystemConfig
from yolov8.utils.resource_manager import ResourceManager, ResourceThresholds
from yolov8.utils.module_registry import ModuleRegistry


class TestEnhancedErrorHandler:
    """测试增强错误处理器"""
    
    def test_basic_error_handling(self):
        """测试基本错误处理"""
        @handle_model_errors
        def failing_function():
            raise ValueError("测试错误")
        
        with pytest.raises(ValueError):
            failing_function()
    
    def test_retry_mechanism(self):
        """测试重试机制"""
        call_count = 0
        
        @EnhancedErrorHandler(ErrorCategory.NETWORK_ERROR)
        def sometimes_failing_function():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise ConnectionError("网络错误")
            return "成功"
        
        result = sometimes_failing_function()
        assert result == "成功"
        assert call_count == 3
    
    def test_fallback_value(self):
        """测试回退值"""
        from yolov8.utils.common.error_management import ErrorStrategy
        
        strategy = ErrorStrategy(
            retry_count=1,
            fallback_value="默认值"
        )
        
        @EnhancedErrorHandler(ErrorCategory.SYSTEM_ERROR, strategy=strategy)
        def always_failing_function():
            raise RuntimeError("总是失败")
        
        result = always_failing_function()
        assert result == "默认值"


class TestStandardizedLogger:
    """测试标准化日志系统"""
    
    def test_logger_creation(self):
        """测试日志器创建"""
        logger = get_logger("test_logger")
        assert logger is not None
        assert logger.name == "test_logger"
    
    def test_sensitive_data_filter(self):
        """测试敏感数据过滤"""
        filter_obj = SensitiveDataFilter()
        
        # 创建模拟日志记录
        class MockRecord:
            def __init__(self, msg):
                self.msg = msg
                self.args = ()
        
        record = MockRecord("用户密码: password=secret123")
        filter_obj.filter(record)
        
        # 检查密码是否被过滤
        assert "secret123" not in record.msg
        assert "***REDACTED***" in record.msg
    
    def test_contextual_logging(self):
        """测试上下文日志"""
        logger = get_logger("test_context")
        
        # 这个测试主要验证不会抛出异常
        logger.info("测试消息", user_id=123, action="test")
        logger.error("错误消息", error_code=500)


class TestConfigValidator:
    """测试配置验证器"""
    
    def test_default_config_creation(self):
        """测试默认配置创建"""
        config = SystemConfig()
        assert config.training.epochs == 100
        assert config.detection.confidence_threshold == 0.25
        assert config.logging.level == "INFO"
    
    def test_config_validation(self):
        """测试配置验证"""
        # 测试有效配置
        valid_config = {
            "training": {
                "epochs": 200,
                "batch_size": 32,
                "learning_rate": 0.001
            },
            "detection": {
                "confidence_threshold": 0.5,
                "iou_threshold": 0.45
            }
        }
        
        config = SystemConfig(**valid_config)
        assert config.training.epochs == 200
        assert config.detection.confidence_threshold == 0.5
    
    def test_invalid_config_validation(self):
        """测试无效配置验证"""
        # 测试无效配置
        invalid_config = {
            "training": {
                "epochs": -10,  # 无效值
                "batch_size": 0   # 无效值
            }
        }
        
        with pytest.raises(Exception):  # Pydantic会抛出ValidationError
            SystemConfig(**invalid_config)
    
    def test_config_file_operations(self):
        """测试配置文件操作"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            config_path = f.name
            f.write("""
training:
  epochs: 150
  batch_size: 24
detection:
  confidence_threshold: 0.3
""")
        
        try:
            validator = ConfigValidator(config_path)
            config = validator.load_and_validate()
            
            assert config.training.epochs == 150
            assert config.training.batch_size == 24
            assert config.detection.confidence_threshold == 0.3
            
        finally:
            Path(config_path).unlink()


class TestResourceManager:
    """测试资源管理器"""
    
    def test_resource_manager_creation(self):
        """测试资源管理器创建"""
        thresholds = ResourceThresholds(
            memory_warning=80.0,
            cpu_warning=75.0
        )
        
        rm = ResourceManager(thresholds)
        assert rm.monitor.thresholds.memory_warning == 80.0
        assert rm.monitor.thresholds.cpu_warning == 75.0
    
    def test_file_manager(self):
        """测试文件管理器"""
        rm = ResourceManager()
        
        with tempfile.NamedTemporaryFile(mode='w', delete=False) as temp_file:
            temp_path = temp_file.name
        
        try:
            # 测试文件管理上下文
            with rm.managed_file(temp_path, 'w') as f:
                f.write("测试内容")
            
            # 验证文件内容
            with rm.managed_file(temp_path, 'r') as f:
                content = f.read()
                assert content == "测试内容"
        
        finally:
            Path(temp_path).unlink()
    
    @pytest.mark.skipif(not hasattr(pytest, 'importorskip'), reason="需要torch")
    def test_gpu_memory_manager(self):
        """测试GPU内存管理器（如果有GPU）"""
        try:
            import torch
            if not torch.cuda.is_available():
                pytest.skip("没有可用的GPU")
        except ImportError:
            pytest.skip("torch未安装")
        
        rm = ResourceManager()
        
        with rm.managed_gpu_memory() as device:
            assert device is not None
            # 这里可以添加更多GPU相关的测试
    
    def test_resource_stats(self):
        """测试资源统计"""
        rm = ResourceManager()
        stats = rm.monitor.get_current_stats()
        
        assert stats.cpu_percent >= 0
        assert stats.memory_percent >= 0
        assert stats.memory_used >= 0
        assert stats.memory_available >= 0


class TestModuleRegistry:
    """测试模块注册器"""
    
    def test_module_registry_creation(self):
        """测试模块注册器创建"""
        registry = ModuleRegistry()
        assert registry.modules == {}
        assert registry.function_map == {}
    
    def test_module_scanning(self):
        """测试模块扫描"""
        # 创建临时Python文件进行测试
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            # 创建测试模块
            test_module = temp_path / "test_module.py"
            test_module.write_text('''
def test_function():
    """测试函数"""
    return "test"

class TestClass:
    """测试类"""
    pass

import os
import sys
''')
            
            registry = ModuleRegistry()
            modules = registry.scan_modules(str(temp_path))
            
            assert len(modules) >= 1
            assert "test_module" in modules
            
            module_info = modules["test_module"]
            assert len(module_info.functions) >= 1
            assert len(module_info.classes) >= 1
            assert "os" in module_info.dependencies
            assert "sys" in module_info.dependencies
    
    def test_duplicate_detection(self):
        """测试重复检测"""
        registry = ModuleRegistry()
        
        # 手动添加一些测试数据
        from yolov8.utils.module_registry import ModuleInfo, FunctionInfo
        
        func1 = FunctionInfo("test_func", "test_func()", "测试函数", 1, 1, "hash1")
        func2 = FunctionInfo("test_func", "test_func()", "测试函数", 1, 1, "hash1")
        
        module1 = ModuleInfo("module1", "/path/to/module1.py", [func1])
        module2 = ModuleInfo("module2", "/path/to/module2.py", [func2])
        
        registry.modules["module1"] = module1
        registry.modules["module2"] = module2
        registry.function_map["test_func"] = ["module1", "module2"]
        
        duplicates = registry.find_duplicate_functions()
        assert len(duplicates) >= 1
        
        duplicate = duplicates[0]
        assert duplicate.function_name == "test_func"
        assert "module1" in duplicate.modules
        assert "module2" in duplicate.modules


def test_integration():
    """集成测试 - 测试各系统协同工作"""
    # 创建资源管理器
    rm = ResourceManager()
    
    # 创建日志器
    logger = get_logger("integration_test")
    
    # 测试带错误处理的函数
    @handle_model_errors
    def test_function():
        logger.info("执行集成测试")
        
        # 使用文件管理
        with rm.managed_file("test_integration.txt", "w") as f:
            f.write("集成测试内容")
        
        return "成功"
    
    result = test_function()
    assert result == "成功"
    
    # 清理
    test_file = Path("test_integration.txt")
    if test_file.exists():
        test_file.unlink()


if __name__ == "__main__":
    # 运行测试
    pytest.main([__file__, "-v"])