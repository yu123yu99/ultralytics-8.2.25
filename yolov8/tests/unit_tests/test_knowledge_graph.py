#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
知识图谱模块单元测试
测试场景时空知识图谱的核心功能
"""
import unittest
from unittest.mock import Mock, patch, MagicMock
import sys
import time
from pathlib import Path

# 添加项目根目录
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


class TestKnowledgeGraphBasic(unittest.TestCase):
    """知识图谱基础功能测试"""

    def setUp(self):
        """测试前准备"""
        try:
            from yolov8.core.knowledge_graph import KnowledgeGraph
            self.KnowledgeGraph = KnowledgeGraph
            self.kg = KnowledgeGraph(history_size=100)
        except ImportError as e:
            self.skipTest(f"知识图谱模块不可用: {e}")

    def test_initialization(self):
        """测试初始化"""
        self.assertEqual(len(self.kg.nodes), 0)
        self.assertEqual(len(self.kg.edges), 0)
        self.assertEqual(self.kg.history_limit, 100)

    def test_add_triplet(self):
        """测试添加三元组"""
        with patch('yolov8.utils.common.event_bus.event_bus.publish'):
            self.kg.add_triplet("Person", "enters", "Room")
        
        self.assertIn("Person", self.kg.nodes)
        self.assertIn("Room", self.kg.nodes)
        self.assertEqual(len(self.kg.edges), 1)

    def test_multiple_triplets(self):
        """测试添加多个三元组"""
        with patch('yolov8.utils.common.event_bus.event_bus.publish'):
            self.kg.add_triplet("Person", "enters", "Room")
            self.kg.add_triplet("Vehicle", "parks_at", "Lot")
            self.kg.add_triplet("Person", "exits", "Room")
        
        self.assertEqual(len(self.kg.nodes), 4)  # Person, Room, Vehicle, Lot
        self.assertEqual(len(self.kg.edges), 3)


class TestKnowledgeGraphSliding(unittest.TestCase):
    """知识图谱滑动窗口测试"""

    def setUp(self):
        """测试前准备"""
        try:
            from yolov8.core.knowledge_graph import KnowledgeGraph
            self.kg = KnowledgeGraph(history_size=5)
        except ImportError as e:
            self.skipTest(f"知识图谱模块不可用: {e}")

    def test_sliding_window(self):
        """测试滑动窗口机制"""
        with patch('yolov8.utils.common.event_bus.event_bus.publish'):
            for i in range(10):
                self.kg.add_triplet(f"Entity{i}", "relates", f"Target{i}")
        
        # 由于 history_limit=5，应该只保留最后5条边
        self.assertLessEqual(len(self.kg.edges), 5)


class TestKnowledgeGraphTimeDecay(unittest.TestCase):
    """知识图谱时序衰减测试"""

    def setUp(self):
        """测试前准备"""
        try:
            from yolov8.core.knowledge_graph import KnowledgeGraph
            self.kg = KnowledgeGraph(history_size=100)
        except ImportError as e:
            self.skipTest(f"知识图谱模块不可用: {e}")

    def test_time_decay_applied(self):
        """测试时序衰减应用"""
        with patch('yolov8.utils.common.event_bus.event_bus.publish'):
            self.kg.add_triplet("A", "relates", "B")
            # 初始权重应该是 1.0
            self.assertEqual(self.kg.edges[0]["weight"], 1.0)

    def test_get_current_graph(self):
        """测试获取当前图谱"""
        with patch('yolov8.utils.common.event_bus.event_bus.publish'):
            self.kg.add_triplet("X", "connects", "Y")
        
        graph = self.kg.get_current_graph()
        self.assertIn("nodes", graph)
        self.assertIn("links", graph)
        self.assertTrue(len(graph["nodes"]) > 0)


class TestKnowledgeGraphCauseTrace(unittest.TestCase):
    """知识图谱因果追溯测试"""

    def setUp(self):
        """测试前准备"""
        try:
            from yolov8.core.knowledge_graph import KnowledgeGraph
            self.kg = KnowledgeGraph(history_size=100)
        except ImportError as e:
            self.skipTest(f"知识图谱模块不可用: {e}")

    def test_trace_cause_empty(self):
        """测试空图谱的因果追溯"""
        path = self.kg.trace_cause("NonExistent")
        self.assertEqual(len(path), 0)

    def test_trace_cause_single(self):
        """测试单条边的因果追溯"""
        with patch('yolov8.utils.common.event_bus.event_bus.publish'):
            self.kg.add_triplet("Cause", "leads_to", "Effect")
        
        path = self.kg.trace_cause("Effect")
        self.assertEqual(len(path), 1)
        self.assertEqual(path[0]["src"], "Cause")

    def test_trace_cause_chain(self):
        """测试链式因果追溯"""
        with patch('yolov8.utils.common.event_bus.event_bus.publish'):
            self.kg.add_triplet("Root", "causes", "Middle")
            self.kg.add_triplet("Middle", "causes", "Final")
        
        path = self.kg.trace_cause("Final")
        # 应该追溯到 Middle -> Root
        self.assertGreaterEqual(len(path), 1)


class TestKnowledgeGraphLogicAudit(unittest.TestCase):
    """知识图谱逻辑审计测试"""

    def setUp(self):
        """测试前准备"""
        try:
            from yolov8.core.knowledge_graph import KnowledgeGraph
            self.kg = KnowledgeGraph(history_size=100)
        except ImportError as e:
            self.skipTest(f"知识图谱模块不可用: {e}")

    def test_audit_normal_triplet(self):
        """测试普通三元组不触发告警"""
        with patch('yolov8.utils.common.event_bus.event_bus.publish') as mock_publish:
            self.kg.add_triplet("Worker", "enters", "Office")
            # 检查是否发布了 KNOWLEDGE_GRAPH_SYNC 事件（正常更新）
            calls = [call for call in mock_publish.call_args_list 
                    if call[0][0] == "KNOWLEDGE_GRAPH_SYNC"]
            self.assertTrue(len(calls) > 0)

    def test_audit_violation_detection(self):
        """测试违规检测触发告警"""
        with patch('yolov8.utils.common.event_bus.event_bus.publish') as mock_publish:
            # 添加可能触发告警的三元组
            self.kg.add_triplet("Unauthorized_Person", "access", "Danger_Zone")
            # 检查是否发布了 SYS_ALARM 事件
            calls = [call for call in mock_publish.call_args_list 
                    if call[0][0] == "SYS_ALARM"]
            self.assertTrue(len(calls) > 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
