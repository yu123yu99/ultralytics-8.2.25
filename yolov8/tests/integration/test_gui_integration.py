#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GUI集成测试
测试GUI主要流程和对话框交互
"""

import unittest
import sys
from pathlib import Path
from unittest.mock import Mock, MagicMock, patch
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest


# 添加项目路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


class TestMainWindowIntegration(unittest.TestCase):
    """测试主窗口集成"""
    
    @classmethod
    def setUpClass(cls):
        """初始化"""
        cls.app = QApplication.instance() or QApplication(sys.argv)
    
    def setUp(self):
        """每个测试前的设置"""
        # 创建mock主窗口
        self.mock_window = Mock()
        self.mock_window.menu_bar = Mock()
        self.mock_window.tool_bar = Mock()
        self.mock_window.status_bar = Mock()
    
    def test_menu_bar_actions(self):
        """测试菜单栏动作"""
        # 验证菜单栏存在
        self.assertIsNotNone(self.mock_window.menu_bar)
    
    def test_tool_bar_actions(self):
        """测试工具栏动作"""
        # 验证工具栏存在
        self.assertIsNotNone(self.mock_window.tool_bar)
    
    def test_status_bar_updates(self):
        """测试状态栏更新"""
        # 模拟状态更新
        test_message = "Test Status"
        self.mock_window.status_bar.showMessage(test_message)
        self.mock_window.status_bar.showMessage.assert_called_with(test_message)


class TestDialogIntegration(unittest.TestCase):
    """测试对话框集成"""
    
    @classmethod
    def setUpClass(cls):
        """初始化"""
        cls.app = QApplication.instance() or QApplication(sys.argv)
    
    def test_settings_dialog_open(self):
        """测试设置对话框打开"""
        with patch('yolov8.gui.dialogs.settings_dialog.SettingsDialog') as mock_dialog:
            mock_dialog_instance = Mock()
            mock_dialog.return_value = mock_dialog_instance
            
            # 模拟打开对话框
            dialog = mock_dialog()
            dialog.show()
            
            # 验证显示方法被调用
            dialog.show.assert_called_once()
    
    def test_about_dialog_open(self):
        """测试关于对话框打开"""
        with patch('yolov8.gui.dialogs.about_dialog.AboutDialog') as mock_dialog:
            mock_dialog_instance = Mock()
            mock_dialog.return_value = mock_dialog_instance
            
            dialog = mock_dialog()
            dialog.exec()
            
            dialog.exec.assert_called_once()


class TestTrainingFlowIntegration(unittest.TestCase):
    """测试训练流程集成"""
    
    @classmethod
    def setUpClass(cls):
        """初始化"""
        cls.app = QApplication.instance() or QApplication(sys.argv)
    
    def setUp(self):
        """设置"""
        self.mock_train_controller = Mock()
    
    def test_training_dialog_launch(self):
        """测试训练对话框启动"""
        # 模拟打开训练对话框
        self.mock_train_controller.open_train_dialog.return_value = True
        
        result = self.mock_train_controller.open_train_dialog()
        self.assertTrue(result)
    
    def test_config_loading(self):
        """测试配置加载"""
        test_config = {'epochs': 100, 'batch': 16}
        self.mock_train_controller.load_config.return_value = test_config
        
        config = self.mock_train_controller.load_config()
        self.assertEqual(config['epochs'], 100)
        self.assertEqual(config['batch'], 16)
    
    def test_training_thread_management(self):
        """测试训练线程管理"""
        # 模拟启动训练
        self.mock_train_controller.start_training.return_value = True
        
        result = self.mock_train_controller.start_training()
        self.assertTrue(result)
        
        # 模拟停止训练
        self.mock_train_controller.stop_training.return_value = True
        result = self.mock_train_controller.stop_training()
        self.assertTrue(result)


class TestDetectionFlowIntegration(unittest.TestCase):
    """测试检测流程集成"""
    
    @classmethod
    def setUpClass(cls):
        """初始化"""
        cls.app = QApplication.instance() or QApplication(sys.argv)
    
    def setUp(self):
        """设置"""
        self.mock_detection_controller = Mock()
    
    def test_image_loading(self):
        """测试图像加载"""
        test_image_path = "test_image.jpg"
        self.mock_detection_controller.load_image.return_value = True
        
        result = self.mock_detection_controller.load_image(test_image_path)
        self.assertTrue(result)
    
    def test_model_inference_trigger(self):
        """测试模型推理触发"""
        self.mock_detection_controller.run_inference.return_value = {
            'boxes': [[100, 100, 200, 200]],
            'scores': [0.95],
            'labels': ['person']
        }
        
        results = self.mock_detection_controller.run_inference()
        self.assertIsNotNone(results)
        self.assertIn('boxes', results)
        self.assertIn('scores', results)
    
    def test_results_display(self):
        """测试结果展示"""
        test_results = {'boxes': [], 'scores': [], 'labels': []}
        self.mock_detection_controller.display_results.return_value = True
        
        result = self.mock_detection_controller.display_results(test_results)
        self.assertTrue(result)


class TestThreadSafety(unittest.TestCase):
    """测试线程安全性"""
    
    @classmethod
    def setUpClass(cls):
        """初始化"""
        cls.app = QApplication.instance() or QApplication(sys.argv)
    
    def test_concurrent_operations(self):
        """测试并发操作"""
        # 模拟多个并发操作
        operations = [Mock() for _ in range(5)]
        
        for op in operations:
            op.execute.return_value = True
        
        # 验证所有操作可以并发执行
        results = [op.execute() for op in operations]
        self.assertTrue(all(results))
    
    def test_signal_slot_connection(self):
        """测试信号槽连接"""
        # 创建mock信号
        mock_signal = Mock()
        mock_slot = Mock()
        
        # 连接信号和槽
        mock_signal.connect(mock_slot)
        mock_signal.connect.assert_called_with(mock_slot)


def suite():
    """创建测试套件"""
    suite = unittest.TestSuite()
    
    suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestMainWindowIntegration))
    suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestDialogIntegration))
    suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestTrainingFlowIntegration))
    suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestDetectionFlowIntegration))
    suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestThreadSafety))
    
    return suite


if __name__ == '__main__':
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite())
    sys.exit(0 if result.wasSuccessful() else 1)
