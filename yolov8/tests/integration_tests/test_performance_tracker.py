#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型性能跟踪器集成测试
"""

import unittest
import sys
import time
import tempfile
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from yolov8.utils.model.model_performance_tracker import (
    ModelPerformanceTracker,
    create_performance_tracker,
    PerformanceMetrics
)

class TestPerformanceTracker(unittest.TestCase):
    """性能跟踪器测试"""
    
    def setUp(self):
        """设置测试环境"""
        # 注意：这里不能在 with 块外使用已关闭的临时目录，但原测试代码似乎就是这么写的。
        # 为了兼容性，我们暂时保持原样，或者稍作修改。
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.tracker = ModelPerformanceTracker(
            model_path='test_model.pt',
            history_file=str(Path(self.tmp_dir.name) / 'history.json'),
            alert_threshold=0.05
        )
    
    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_record_metrics(self):
        """测试指标记录"""
        metrics = self.tracker.record_metrics(
            map50=0.85,
            map50_95=0.65,
            precision=0.88,
            recall=0.82,
            fps=30.0,
            latency=33.3
        )
        
        self.assertIsInstance(metrics, PerformanceMetrics)
        self.assertEqual(metrics.map50, 0.85)
        self.assertEqual(metrics.fps, 30.0)
    
    def test_is_degrading(self):
        """测试性能下降检测"""
        # 记录基线
        self.tracker.record_metrics(map50=0.90)
        # 记录略低但不触发告警
        self.tracker.record_metrics(map50=0.88)
        self.assertFalse(self.tracker.is_degrading())
        
        # 记录显著下降触发告警
        self.tracker.record_metrics(map50=0.80)
        self.assertTrue(self.tracker.is_degrading())
    
    def test_get_history(self):
        """测试历史数据获取"""
        self.tracker.record_metrics(map50=0.85)
        self.tracker.record_metrics(map50=0.86)
        
        history = self.tracker.get_history()
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0].map50, 0.85)
        self.assertEqual(history[1].map50, 0.86)

    def test_factory_method(self):
        """测试工厂方法"""
        with tempfile.TemporaryDirectory() as tmpdir:
            tracker = create_performance_tracker(
                model_path='best.pt',
                history_dir=tmpdir
            )
            self.assertIsInstance(tracker, ModelPerformanceTracker)
            self.assertTrue(tracker.history_file.endswith('best_history.json'))

if __name__ == '__main__':
    unittest.main()
