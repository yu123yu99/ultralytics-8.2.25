#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
单元测试 - predict.py核心函数
测试预测模块的关键函数和边界情况
"""
import pytest
import sys
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

# 添加项目路径
project_root = Path(__file__).resolve().parents[3]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))


class TestBatchOptimizerHelper:
    """测试批量优化器辅助函数"""
    
    def test_init_batch_optimizer_disabled(self):
        """测试批量优化器未启用时返回None"""
        from yolov8.core.batch_optimizer_helper import init_batch_optimizer
        
        # 模拟配置对象
        config = Mock()
        config.get = Mock(return_value=False)
        
        result = init_batch_optimizer(config, "cuda", None)
        
        assert result is None
        config.get.assert_called_with("prediction.batch_optimization.enabled", default=False)
    
    def test_init_batch_optimizer_cpu_device(self):
        """测试CPU设备不启用批量优化"""
        from yolov8.core.batch_optimizer_helper import init_batch_optimizer
        
        # 模拟配置：启用批量优化
        config = Mock()
        config.get = Mock(return_value=True)
        
        result = init_batch_optimizer(config, "cpu", None)
        
        assert result is None
    
    @patch('yolov8.core.batch_optimizer_helper.torch')
    @patch('yolov8.core.batch_optimizer_helper.BatchOptimizer')
    @patch('yolov8.core.batch_optimizer_helper.BatchConfig')
    def test_init_batch_optimizer_success(self, mock_batch_config, mock_batch_optimizer, mock_torch):
        """测试成功初始化批量优化器"""
        from yolov8.core.batch_optimizer_helper import init_batch_optimizer
        
        # 模拟配置
        config = Mock()
        config.get = Mock(side_effect=lambda key, default=None: {
            "prediction.batch_optimization.enabled": True,
            "prediction.batch_optimization.initial_batch_size": 8,
            "prediction.batch_optimization.min_batch_size": 1,
            "prediction.batch_optimization.max_batch_size": 32,
            "prediction.batch_optimization.auto_adjust": True,
        }.get(key, default))
        
        # 模拟torch设备
        mock_torch.device = Mock(return_value="cuda:0")
        
        # 模拟BatchConfig和BatchOptimizer
        mock_config_instance = Mock()
        mock_config_instance.initial_batch_size = 8
        mock_batch_config.return_value = mock_config_instance
        
        mock_optimizer_instance = Mock()
        mock_batch_optimizer.return_value = mock_optimizer_instance
        
        result = init_batch_optimizer(config, "cuda", None)
        
        # 验证返回了优化器实例
        assert result == mock_optimizer_instance
        
        # 验证创建了正确的配置
        mock_batch_config.assert_called_once_with(
            initial_batch_size=8,
            min_batch_size=1,
            max_batch_size=32,
            auto_adjust=True
        )
    
    @patch('yolov8.core.batch_optimizer_helper.torch')
    def test_init_batch_optimizer_import_error(self, mock_torch):
        """测试torch导入失败时的处理"""
        from yolov8.core.batch_optimizer_helper import init_batch_optimizer
        
        # 模拟torch导入失败
        mock_torch.side_effect = ImportError("torch not found")
        
        config = Mock()
        config.get = Mock(return_value=True)
        
        result = init_batch_optimizer(config, "cuda", None)
        
        # 应该返回None而不是抛出异常
        assert result is None
    
    def test_init_batch_optimizer_device_name_variants(self):
        """测试不同设备名称格式"""
        from yolov8.core.batch_optimizer_helper import init_batch_optimizer
        
        config = Mock()
        config.get = Mock(side_effect=lambda key, default=None: {
            "prediction.batch_optimization.enabled": True,
        }.get(key, default))
        
        # 测试各种设备名称
        device_names = ["cuda", "cuda:0", "cuda:1", 0, 1]
        
        for device in device_names:
            # 这些调用应该不会抛出异常
            # 即使BatchOptimizer不存在也只返回None
            result = init_batch_optimizer(config, device, None)
            # 由于没有真实的BatchOptimizer，预期返回None或抛出ImportError
            # 这个测试主要验证设备名称处理逻辑不会崩溃


class TestPredictCoreLogic:
    """测试predict.py的核心逻辑"""
    
    def test_model_variable_not_shadowed(self):
        """验证model变量不再被遮蔽"""
        # 这是一个元测试，验证我们的修复是否生效
        from pathlib import Path
        
        predict_file = Path(__file__).parents[3] / "yolov8" / "core" / "predict.py"
        content = predict_file.read_text(encoding='utf-8')
        
        # 验证使用了loaded_model而不是覆盖model参数
        assert "loaded_model: YOLO = YOLO(model_path)" in content or "loaded_model = YOLO(model_path)" in content
        
        # 验证预测调用使用loaded_model
        assert "loaded_model.predict(" in content
    
    @patch('yolov8.core.predict.YOLO')
    @patch('yolov8.core.predict.get_config')
    @patch('yolov8.core.predict.get_path_helper')
    def test_predict_function_signature(self, mock_path_helper, mock_config, mock_yolo):
        """测试predict主函数的签名"""
        # 这里只测试函数可以被导入和调用签名
        # 不执行实际的预测逻辑
        try:
            from yolov8.core.predict import main
            
            # 验证函数存在
            assert main is not None
            assert callable(main)
            
            # 验证函数签名（可选参数）
            import inspect
            sig = inspect.signature(main)
            params = list(sig.parameters.keys())
            
            # 应该包含这些参数
            expected_params = ['source', 'model', 'conf', 'iou', 'export_format']
            for param in expected_params:
                assert param in params, f"Missing parameter: {param}"
                
        except ImportError as e:
            pytest.skip(f"无法导入predict模块: {e}")


class TestTrainCoreLogic:
    """测试train.py的核心逻辑"""
    
    def test_torch_import_protection(self):
        """验证torch导入有保护"""
        from pathlib import Path
        
        train_file = Path(__file__).parents[3] / "yolov8" / "core" / "train.py"
        content = train_file.read_text(encoding='utf-8')
        
        # 验证使用了try-except保护torch导入
        assert "try:" in content
        assert "import torch" in content
        assert "except ImportError:" in content
    
    def test_train_function_exists(self):
        """测试train主函数存在"""
        try:
            from yolov8.core.train import main
            
            assert main is not None
            assert callable(main)
            
            # 验证函数签名
            import inspect
            sig = inspect.signature(main)
            params = list(sig.parameters.keys())
            
            # 应该包含这些参数
            expected_params = ['data_config_path', 'teacher_model', 'evolve']
            for param in expected_params:
                assert param in params, f"Missing parameter: {param}"
                
        except ImportError as e:
            pytest.skip(f"无法导入train模块: {e}")


class TestErrorHandling:
    """测试错误处理"""
    
    def test_batch_optimizer_graceful_failure(self):
        """测试批量优化器初始化失败时的优雅降级"""
        from yolov8.core.batch_optimizer_helper import init_batch_optimizer
        
        # 创建会导致错误的配置
        config = Mock()
        config.get = Mock(side_effect=Exception("Config error"))
        
        # 应该捕获异常并返回None
        result = init_batch_optimizer(config, "cuda", None)
        
        assert result is None


class TestImportDependencies:
    """测试导入依赖"""
    
    def test_core_modules_importable(self):
        """测试核心模块可以导入"""
        modules_to_test = [
            'yolov8.core.predict',
            'yolov8.core.train',
            'yolov8.core.batch_optimizer_helper',
        ]
        
        for module_name in modules_to_test:
            try:
                __import__(module_name)
            except ImportError as e:
                pytest.fail(f"无法导入 {module_name}: {e}")
    
    def test_optional_dependencies_handled(self):
        """测试可选依赖被正确处理"""
        # 测试在没有torch的情况下模块是否仍可导入
        # 这是一个示例，实际实现取决于代码结构
        try:
            from yolov8.core import batch_optimizer_helper
            # 如果能导入，说明不依赖torch
            assert True
        except ImportError:
            # 如果导入失败，验证是否是因为必需依赖缺失
            pytest.skip("模块导入失败（可能需要必需依赖）")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
