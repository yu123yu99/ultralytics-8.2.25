#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
运行时性能监控Dashboard单元测试
"""
import unittest
import time
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from yolov8.utils.monitoring.runtime_dashboard import (
    get_dashboard,
    RuntimeDashboard,
    PerformanceSnapshot,
    AlertThreshold
)


class TestPerformanceSnapshot(unittest.TestCase):
    """性能快照数据类测试"""
    
    def test_snapshot_with_data(self):  
        """测试带数据的快照"""
        import time
        snapshot = PerformanceSnapshot(
            timestamp=time.time(),
            cpu_percent=50.0,
            memory_percent=60.0,
            memory_used_mb=1000.0,
            gpu_percent=70.0
        )
        self.assertEqual(snapshot.cpu_percent, 50.0)
        self.assertEqual(snapshot.memory_percent, 60.0)
        self.assertEqual(snapshot.gpu_percent, 70.0)


class TestAlertThreshold(unittest.TestCase):
    """告警阈值测试"""
    
    def test_default_thresholds(self):
        """测试默认阈值"""
        threshold = AlertThreshold()
        self.assertEqual(threshold.cpu_warning, 80.0)
        self.assertEqual(threshold.cpu_critical, 95.0)
        self.assertEqual(threshold.memory_warning, 80.0)
    
    def test_custom_thresholds(self):
        """测试自定义阈值"""
        threshold = AlertThreshold(
            cpu_warning=70.0,
            cpu_critical=90.0
        )
        self.assertEqual(threshold.cpu_warning, 70.0)
        self.assertEqual(threshold.cpu_critical, 90.0)


class TestRuntimeDashboard(unittest.TestCase):
    """运行时Dashboard测试"""
    
    def setUp(self):
        """设置测试"""
        # 获取新实例（清理之前的实例）
        RuntimeDashboard._instance = None
        RuntimeDashboard._initialized = False
        self.dashboard = get_dashboard()
    
    def tearDown(self):
        """清理测试"""
        if self.dashboard._running:
            self.dashboard.stop()
    
    def test_singleton_pattern(self):
        """测试单例模式"""
        dashboard1 = get_dashboard()
        dashboard2 = get_dashboard()
        self.assertIs(dashboard1, dashboard2)
    
    def test_start_stop_monitoring(self):
        """测试启动和停止监控"""
        self.dashboard.start()
        self.assertTrue(self.dashboard._running)
        
        self.dashboard.stop()
        self.assertFalse(self.dashboard._running)
    
    def test_get_snapshot(self):
        """测试获取快照"""
        self.dashboard.start()
        time.sleep(2)  # 等待收集数据
        
        snapshot = self.dashboard.get_current_snapshot()
        self.assertIsInstance(snapshot, PerformanceSnapshot)
        self.assertIsNotNone(snapshot.cpu_percent)
        self.assertIsNotNone(snapshot.memory_percent)
        
        self.dashboard.stop()
    
    def test_record_inference(self):
        """测试记录推理"""
        self.dashboard.start()
        time.sleep(1)  # 等待初始化
        
        # 记录一些推理
        self.dashboard.record_inference(0.05)  # 50ms
        self.dashboard.record_inference(0.03)  # 30ms
        self.dashboard.record_inference(0.04)  # 40ms
        
        time.sleep(1)
        snapshot = self.dashboard.get_current_snapshot()
        if snapshot:
            self.assertIsNotNone(snapshot.inference_fps)
        
        self.dashboard.stop()
    
    def test_get_statistics(self):
        """测试获取统计信息"""
        self.dashboard.start()
        time.sleep(2)
        
        stats = self.dashboard.get_statistics()
        self.assertIn('cpu', stats)
        self.assertIn('memory', stats)
        
        # 检查统计结构
        cpu_stats = stats['cpu']
        self.assertIn('avg', cpu_stats)
        self.assertIn('max', cpu_stats)
        self.assertIn('current', cpu_stats)
        
        self.dashboard.stop()
    
    def test_callback_registration(self):
        """测试回调注册"""
        callback_called = {'update': False, 'alert': False}
        
        def update_callback(snapshot):
            callback_called['update'] = True
        
        def alert_callback(metric, level, value):
            callback_called['alert'] = True
        
        self.dashboard.add_update_callback(update_callback)
        self.dashboard.add_alert_callback(alert_callback)
        
        # 验证回调已注册
        self.assertIn(update_callback, self.dashboard._update_callbacks)
        self.assertIn(alert_callback, self.dashboard._alert_callbacks)
    
    def test_export_data(self):
        """测试数据导出"""
        self.dashboard.start()
        time.sleep(2)
        
        data = self.dashboard.export_data()
        # export_data返回快照列表
        self.assertIsInstance(data, list)
        if len(data) > 0:
            snapshot_dict = data[0]
            self.assertIn('timestamp', snapshot_dict)
            self.assertIn('cpu_percent', snapshot_dict)
        
        self.dashboard.stop()


if __name__ == '__main__':
    unittest.main()
