#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分布式训练集成测试
"""

import unittest
import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(project_root))

from yolov8.utils.distributed_training import DistributedTrainingManager  # noqa: E402
from yolov8.utils.distributed_training import get_distributed_manager  # noqa: E402


class TestDistributedTraining(unittest.TestCase):
    """分布式训练测试"""

    def setUp(self):
        """设置测试环境"""
        self.manager = DistributedTrainingManager()

    def test_detect_available_gpus(self):
        """测试GPU检测"""
        gpus = self.manager.detect_available_gpus()
        self.assertIsInstance(gpus, list)
        # 即使没有GPU，也应该返回空列表而不是异常

    def test_find_free_port(self):
        """测试端口查找"""
        port = self.manager.find_free_port()
        self.assertIsInstance(port, int)
        self.assertGreater(port, 0)
        self.assertLess(port, 65536)

    def test_setup_multi_node(self):
        """测试多节点设置"""
        node_list = ["192.168.1.1", "192.168.1.2"]
        result = self.manager.setup_multi_node(node_list, gpus_per_node=2)
        self.assertTrue(result)
        self.assertEqual(len(self.manager.node_list), 2)

    def test_create_multi_node_command(self):
        """测试多节点命令创建"""
        node_list = ["192.168.1.1", "192.168.1.2"]
        self.manager.setup_multi_node(node_list, gpus_per_node=2)
        commands = self.manager.create_multi_node_command(
            "test_script.py", node_list, gpus_per_node=2
        )
        self.assertEqual(len(commands), 2)
        self.assertIn("192.168.1.1", commands)
        self.assertIn("192.168.1.2", commands)

    def test_get_least_loaded_gpus(self):
        """测试负载均衡"""
        gpus = self.manager.get_least_loaded_gpus(2)
        self.assertIsInstance(gpus, list)
        # 即使没有GPU，也应该返回空列表

    def test_checkpoint_management(self):
        """测试检查点管理"""
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            self.manager.set_checkpoint_dir(tmpdir)
            self.manager.save_checkpoint_info("test.pt", {"epoch": 10})
            checkpoint = self.manager.get_latest_checkpoint()
            self.assertEqual(checkpoint, "test.pt")

    def test_failure_handling(self):
        """测试失败处理"""
        self.manager.max_failures = 3
        self.manager.auto_resume = True

        # 模拟失败
        error = Exception("Test error")
        context = {"epoch": 5}

        should_retry = self.manager.handle_training_failure(error, context)
        self.assertEqual(self.manager.failure_count, 1)
        # 没有检查点时不能自动恢复。
        self.assertFalse(should_retry)

        self.manager.last_checkpoint = "checkpoint.pt"
        self.assertTrue(self.manager.handle_training_failure(error, context))

        self.assertFalse(self.manager.handle_training_failure(error, context))
        self.assertEqual(self.manager.failure_count, self.manager.max_failures)

    def test_performance_monitoring(self):
        """测试性能监控"""
        self.manager.start_performance_monitoring(interval=0.1)
        import time

        time.sleep(0.3)  # 等待几个监控周期
        self.manager.stop_performance_monitoring()

        report = self.manager.get_performance_report()
        self.assertIsInstance(report, dict)

    def test_get_statistics(self):
        """测试统计信息获取"""
        stats = self.manager.get_statistics()
        self.assertIsInstance(stats, dict)
        self.assertIn("total_trainings", stats)
        self.assertIn("available_gpus", stats)

    def test_get_distributed_manager(self):
        """测试全局管理器获取"""
        manager = get_distributed_manager()
        self.assertIsInstance(manager, DistributedTrainingManager)


if __name__ == "__main__":
    unittest.main()
