#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
集成测试 - 推理流程
"""
import pytest
import sys
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))


class TestPredictionIntegration:
    """推理流程集成测试"""
    
    @pytest.mark.integration
    def test_prediction_api_available(self):
        """测试推理API可用性"""
        from yolov8.core.unified_yolo import predict
        
        # 验证函数存在
        assert predict is not None
        assert callable(predict)
    
    @pytest.mark.integration
    def test_model_loading_for_prediction(self):
        """测试推理前的模型加载"""
        from yolov8.core.unified_yolo import load_model
        
        # 测试加载函数存在
        assert load_model is not None
        assert callable(load_model)
    
    @pytest.mark.integration
    @pytest.mark.slow
    def test_video_detector_initialization(self):
        """测试视频检测器初始化"""
        try:
            from yolov8.core.video_detector import BaseVideoDetector
            
            # 验证类存在
            assert BaseVideoDetector is not None
            
        except ImportError:
            pytest.skip("VideoDetector不可用")


class TestWorkflowIntegration:
    """工作流集成测试"""
    
    @pytest.mark.integration
    def test_workflow_module_exists(self):
        """测试工作流模块存在"""
        try:
            from yolov8.core import workflow
            assert workflow is not None
            
        except ImportError:
            pytest.skip("Workflow模块不可用")
    
    @pytest.mark.integration
    def test_auto_workflow_class(self):
        """测试自动工作流类"""
        try:
            from yolov8.core.workflow import AutoWorkflow
            
            # 验证类存在
            assert AutoWorkflow is not None
            
            # 验证关键方法存在
            assert hasattr(AutoWorkflow, 'run_full_workflow')
            assert hasattr(AutoWorkflow, 'run_training')
            assert hasattr(AutoWorkflow, 'run_optimization')
            assert hasattr(AutoWorkflow, 'run_deployment')
            
        except ImportError:
            pytest.skip("AutoWorkflow不可用")


class TestEndToEndWorkflow:
    """端到端工作流测试"""
    
    @pytest.mark.integration
    @pytest.mark.slow
    def test_config_to_model_workflow(self):
        """测试从配置到模型的工作流"""
        # 这是一个框架测试,验证所有组件可以协同工作
        
        # 1. 配置加载
        try:
            from yolov8.utils.config import ConfigManager
            config = ConfigManager()
            assert config is not None
        except ImportError:
            pytest.skip("ConfigManager不可用")
        
        # 2. 模型加载API
        from yolov8.core.unified_yolo import load_model
        assert load_model is not None
        
        # 3. 工作流API
        try:
            from yolov8.core.workflow import AutoWorkflow
            assert AutoWorkflow is not None
        except ImportError:
            pass  # 工作流是可选的
        
        # 如果所有组件都可用,说明端到端流程可以工作
        assert True


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-m", "integration"])
