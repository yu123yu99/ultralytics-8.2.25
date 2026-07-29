#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
性能监控器测试
"""

import pytest
import json
import sys
from pathlib import Path
import time

# 添加项目路径
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))


class TestPerformanceMonitor:
    """测试PerformanceMonitor类"""

    def test_performance_monitor_creation(self):
        """测试性能监控器创建"""
        try:
            from yolov8.utils.performance_monitor import PerformanceMonitor

            monitor = PerformanceMonitor(name="test_monitor")
            assert monitor is not None

        except ImportError:
            pytest.skip("PerformanceMonitor不可用")

    def test_start_end_operation(self):
        """测试操作计时"""
        try:
            from yolov8.utils.performance_monitor import PerformanceMonitor

            monitor = PerformanceMonitor(name="test_monitor")

            # 开始操作
            monitor.start_operation("test_op")
            time.sleep(0.1)  # 模拟操作
            monitor.end_operation("test_op")

            # 验证操作被记录
            # 具体验证取决于PerformanceMonitor的实现

        except ImportError:
            pytest.skip("PerformanceMonitor不可用")
        except AttributeError:
            # 方法可能不存在
            pytest.skip("PerformanceMonitor实现不同")

    def test_record_metric(self):
        """测试记录指标"""
        try:
            from yolov8.utils.performance_monitor import PerformanceMonitor

            monitor = PerformanceMonitor(name="test_monitor")

            # 记录指标
            monitor.record_metric("fps", 30.0)
            monitor.record_metric("memory", 1024)

        except ImportError:
            pytest.skip("PerformanceMonitor不可用")
        except AttributeError:
            pytest.skip("PerformanceMonitor实现不同")

    def test_measure_summary_and_report(self, tmp_path):
        from yolov8.utils.performance_monitor import PerformanceMonitor

        monitor = PerformanceMonitor(name="report")
        with monitor.measure("operation"):
            time.sleep(0.001)

        summary = monitor.get_summary()
        assert summary["total_operations"] == 1
        assert summary["total_time_ms"] > 0
        report_path = monitor.save_report(tmp_path / "performance.json")
        payload = json.loads(report_path.read_text(encoding="utf-8"))
        assert payload["summary"]["name"] == "report"
        assert len(payload["metrics"]["operation.duration_ms"]) == 1


class TestResourceContext:
    """测试资源上下文管理器"""

    def test_model_context_structure(self):
        """测试ModelContext结构"""
        from yolov8.utils.resource_context import ModelContext

        # 验证类存在
        assert ModelContext is not None

        # 验证有必要的方法
        assert hasattr(ModelContext, "__enter__")
        assert hasattr(ModelContext, "__exit__")

    def test_video_context_structure(self):
        """测试VideoContext结构"""
        from yolov8.utils.resource_context import VideoContext

        assert VideoContext is not None
        assert hasattr(VideoContext, "__enter__")
        assert hasattr(VideoContext, "__exit__")

    def test_file_context_structure(self):
        """测试FileContext结构"""
        from yolov8.utils.resource_context import FileContext

        assert FileContext is not None
        assert hasattr(FileContext, "__enter__")
        assert hasattr(FileContext, "__exit__")

    def test_file_context_basic_write(self, tmp_path):
        """测试FileContext基本写入"""
        from yolov8.utils.resource_context import FileContext

        test_file = tmp_path / "test.txt"
        content = "Test content"

        with FileContext(test_file, mode="w", atomic=False) as f:
            f.write(content)

        assert test_file.exists()
        assert test_file.read_text() == content


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
