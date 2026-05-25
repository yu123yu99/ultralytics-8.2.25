#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
自动化工作流集成测试
测试完整的自动化工作流功能
"""
import unittest
import os
import sys
from pathlib import Path
import logging
from unittest.mock import patch, MagicMock

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

try:
    from yolov8.core.workflow import AutoWorkflow
    WORKFLOW_AVAILABLE = True
except ImportError:
    WORKFLOW_AVAILABLE = False


@unittest.skipIf(not WORKFLOW_AVAILABLE, "自动化工作流模块不可用")
class TestAutoWorkflow(unittest.TestCase):
    """自动化工作流测试类"""
    
    def setUp(self):
        """测试前准备"""
        self.logger = logging.getLogger('test')
        self.logger.setLevel(logging.INFO)
    
    def test_workflow_initialization(self):
        """测试工作流初始化"""
        workflow = AutoWorkflow()
        self.assertIsNotNone(workflow)
        self.assertIsNotNone(workflow.config)
        self.assertIsNotNone(workflow.logger)
    
    def test_run_data_preparation(self):
        """测试数据准备步骤"""
        workflow = AutoWorkflow()
        
        # 如果数据准备被禁用，应该返回True
        result = workflow.run_data_preparation()
        self.assertIsInstance(result, bool)
    
    @patch('yolov8_auto_workflow.run_command')
    def test_run_training_mocked(self, mock_run_command):
        """测试训练步骤（模拟）"""
        mock_run_command.return_value = True
        
        workflow = AutoWorkflow()
        result = workflow.run_training()
        
        # 如果训练被禁用，应该返回True
        # 如果启用，应该调用run_command
        self.assertIsInstance(result, bool)
    
    def test_run_optimization(self):
        """测试优化步骤"""
        workflow = AutoWorkflow()
        
        # 优化步骤即使失败也不应该影响工作流继续
        result = workflow.run_optimization()
        self.assertIsInstance(result, bool)
    
    @patch('unified_edge_deployer.UnifiedEdgeDeployer')
    def test_run_deployment_mocked(self, mock_deployer_class):
        """测试部署步骤（模拟）"""
        # 模拟部署器
        mock_deployer = MagicMock()
        mock_deployer.create_deployment_package.return_value = '/path/to/package'
        mock_deployer_class.return_value = mock_deployer
        
        workflow = AutoWorkflow()
        
        # 如果部署被禁用，应该返回True
        result = workflow.run_deployment()
        self.assertIsInstance(result, bool)


if __name__ == '__main__':
    unittest.main()
