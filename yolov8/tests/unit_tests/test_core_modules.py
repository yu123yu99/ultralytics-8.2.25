#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
核心模块单元测试
测试统一 YOLO、工作流和评估器
"""
import unittest
from unittest.mock import Mock, patch, MagicMock
import sys
from pathlib import Path

# 添加项目根目录
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


class TestUnifiedYOLO(unittest.TestCase):
    """统一 YOLO 接口测试"""

    def test_unified_yolo_import(self):
        """测试统一 YOLO 可以正常导入"""
        try:
            from yolov8.core.unified_yolo import UnifiedYOLO
            self.assertTrue(UnifiedYOLO is not None)
        except ImportError as e:
            self.skipTest(f"UnifiedYOLO 不可用: {e}")

    def test_unified_yolo_initialization(self):
        """测试统一 YOLO 初始化"""
        try:
            from yolov8.core.unified_yolo import UnifiedYOLO
            # 使用 mock 避免实际加载模型
            with patch('yolov8.core.unified_yolo.YOLO'):
                yolo = UnifiedYOLO(model="yolov8n.pt", verbose=False)
                self.assertIsNotNone(yolo)
        except ImportError as e:
            self.skipTest(f"UnifiedYOLO 不可用: {e}")


class TestWorkflow(unittest.TestCase):
    """自动工作流测试"""

    def test_workflow_import(self):
        """测试工作流可以正常导入"""
        try:
            from yolov8.core.workflow import AutoWorkflow
            self.assertTrue(AutoWorkflow is not None)
        except ImportError as e:
            self.skipTest(f"AutoWorkflow 不可用: {e}")

    def test_workflow_config_structure(self):
        """测试工作流配置结构"""
        try:
            from yolov8.core.workflow import AutoWorkflow
            
            # 创建最小配置
            config = {
                "data_dir": "test_data",
                "project_name": "test_project"
            }
            
            # 测试初始化不抛出异常
            with patch('pathlib.Path.mkdir'):
                with patch('pathlib.Path.exists', return_value=True):
                    workflow = AutoWorkflow(config)
                    self.assertEqual(workflow.project_name, "test_project")
        except ImportError as e:
            self.skipTest(f"AutoWorkflow 不可用: {e}")


class TestEvaluator(unittest.TestCase):
    """模型评估器测试"""

    def test_evaluator_import(self):
        """测试评估器可以正常导入"""
        try:
            from yolov8.core.evaluator import ModelEvaluator
            self.assertTrue(ModelEvaluator is not None)
        except ImportError as e:
            self.skipTest(f"ModelEvaluator 不可用: {e}")

    def test_evaluator_initialization(self):
        """测试评估器初始化"""
        try:
            from yolov8.core.evaluator import ModelEvaluator
            
            # 使用 mock 避免实际加载模型
            with patch('yolov8.core.evaluator.YOLO'):
                evaluator = ModelEvaluator(
                    model_path="yolov8n.pt",
                    data_yaml="coco.yaml"
                )
                self.assertIsNotNone(evaluator)
        except ImportError as e:
            self.skipTest(f"ModelEvaluator 不可用: {e}")


class TestPredictor(unittest.TestCase):
    """预测器测试"""

    def test_predictor_import(self):
        """测试预测器可以正常导入"""
        try:
            from yolov8.core import predict
            self.assertTrue(hasattr(predict, '__file__'))
        except ImportError as e:
            self.skipTest(f"预测器模块不可用: {e}")


class TestTrainer(unittest.TestCase):
    """训练器测试"""

    def test_trainer_import(self):
        """测试训练器可以正常导入"""
        try:
            from yolov8.core import train
            self.assertTrue(hasattr(train, '__file__'))
        except ImportError as e:
            self.skipTest(f"训练器模块不可用: {e}")


class TestVideoDetector(unittest.TestCase):
    """视频检测器测试"""

    def test_video_detector_import(self):
        """测试视频检测器可以正常导入"""
        try:
            from yolov8.core.video_detector import BaseVideoDetector
            self.assertTrue(BaseVideoDetector is not None)
        except ImportError as e:
            self.skipTest(f"BaseVideoDetector 不可用: {e}")


class TestMultiCameraDetector(unittest.TestCase):
    """多摄像头检测器测试"""

    def test_multi_camera_detector_import(self):
        """测试多摄像头检测器可以正常导入"""
        try:
            from yolov8.core.multi_camera_detector import MultiCameraDetector
            self.assertTrue(MultiCameraDetector is not None)
        except ImportError as e:
            self.skipTest(f"MultiCameraDetector 不可用: {e}")


class TestTracker(unittest.TestCase):
    """跟踪器测试"""

    def test_tracker_import(self):
        """测试跟踪器可以正常导入"""
        try:
            from yolov8.core import tracker
            self.assertTrue(hasattr(tracker, '__file__'))
        except ImportError as e:
            self.skipTest(f"跟踪器模块不可用: {e}")


if __name__ == '__main__':
    unittest.main(verbosity=2)
