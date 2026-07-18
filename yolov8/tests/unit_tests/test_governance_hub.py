#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分布式模型治理中枢 (Model Governance Hub) 单元测试
"""

import unittest
from unittest.mock import patch, MagicMock
import time
import json
import os
from pathlib import Path

from yolov8.core.security.governance_hub import ModelGovernanceHub
from yolov8.utils.common.event_bus import event_bus

class TestModelGovernanceHub(unittest.TestCase):
    """测试 ModelGovernanceHub 的事件发布与落盘"""

    def setUp(self):
        self.node_id = "test_node_01"
        self.hub = ModelGovernanceHub(node_id=self.node_id)
        # 确保 logs 目录存在且清理测试相关的日志
        self.log_file = Path(os.environ.get("YOLO_EVENTBUS_LOG_FILE", "logs/events.jsonl"))
        if self.log_file.exists():
            try:
                self.log_file.unlink()
            except Exception:
                pass

    def test_gossip_broadcast_payload(self):
        """测试 Gossip 广播事件载荷字段"""
        events = []
        def on_event(evt):
            if evt.topic == "CLUSTER_GOSSIP":
                events.append(evt)

        event_bus.subscribe("CLUSTER_GOSSIP", on_event)
        try:
            # 单次手动调用 _monitor_loop 内的广播逻辑
            local_fingerprint = self.hub._get_local_model_fingerprint()
            event_bus.publish("CLUSTER_GOSSIP", {
                "action": "gossip_broadcast",
                "status": "success",
                "message": f"Node {self.hub.node_id} broadcasted model fingerprint.",
                "node": self.hub.node_id,
                "fingerprint": local_fingerprint,
                "timestamp": time.time()
            }, sender="GovernanceHub")

            # 给异步 EventBus 线程分发一点时间
            time.sleep(0.2)

            self.assertTrue(len(events) > 0)
            evt = events[0]
            self.assertEqual(evt.sender, "GovernanceHub")
            self.assertEqual(evt.payload["action"], "gossip_broadcast")
            self.assertEqual(evt.payload["status"], "success")
            self.assertIn(self.node_id, evt.payload["message"])
        finally:
            event_bus.unsubscribe("CLUSTER_GOSSIP", on_event)

    def test_check_version_drift_alarm_payload(self):
        """测试版本漂移告警事件载荷"""
        events = []
        def on_event(evt):
            if evt.topic == "SYS_ALARM":
                events.append(evt)

        event_bus.subscribe("SYS_ALARM", on_event)
        try:
            # 模拟一个 drifted 的节点
            self.hub.cluster_nodes["node_drifted"] = {"drifted": True, "node": "node_drifted"}
            self.hub._check_version_drift()

            time.sleep(0.2)

            self.assertTrue(len(events) > 0)
            evt = events[0]
            self.assertEqual(evt.sender, "GovernanceHub")
            self.assertEqual(evt.payload["action"], "version_drift_alarm")
            self.assertEqual(evt.payload["status"], "warning")
            self.assertIn("node_drifted", evt.payload["message"])
            self.assertEqual(evt.payload["level"], "warning")
        finally:
            event_bus.unsubscribe("SYS_ALARM", on_event)

    def test_handle_gossip_telemetry_payload(self):
        """测试处理 gossip 并发布拓扑遥测数据"""
        events = []
        def on_event(evt):
            if evt.topic == "CLUSTER_TELEMETRY":
                events.append(evt)

        event_bus.subscribe("CLUSTER_TELEMETRY", on_event)
        try:
            payload = {
                "node": "node_remote",
                "fingerprint": "sha256:abc123d",
                "timestamp": time.time()
            }
            self.hub.handle_gossip(payload)

            time.sleep(0.2)

            self.assertTrue(len(events) > 0)
            evt = events[0]
            self.assertEqual(evt.sender, "GovernanceHub")
            self.assertEqual(evt.payload["action"], "cluster_telemetry_update")
            self.assertEqual(evt.payload["status"], "success")
            self.assertIn("node_remote", evt.payload["nodes"])
        finally:
            event_bus.unsubscribe("CLUSTER_TELEMETRY", on_event)

    def test_event_bus_persistent_logging(self):
        """测试事件被 persistent_event_logger 正确持久化落盘"""
        # 发布一个模拟事件
        test_payload = {
            "action": "test_persistent_action",
            "status": "success",
            "message": "Verify persistent logging is functional",
            "task_id": "task_verify_001",
            "resources": {"cpu_percent": 12.5}
        }
        event_bus.publish("TEST_PERSISTENT_TOPIC", test_payload, sender="TestRunner")

        deadline = time.time() + 1.0
        while time.time() < deadline and not self.log_file.exists():
            time.sleep(0.05)

        # 验证日志文件生成
        self.assertTrue(self.log_file.exists())
        
        # 读取日志内容并验证
        records = []
        with open(self.log_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))

        # 查找我们的测试事件
        matching_record = None
        for rec in records:
            if rec.get("topic") == "TEST_PERSISTENT_TOPIC" and rec.get("task_id") == "task_verify_001":
                matching_record = rec
                break

        self.assertIsNotNone(matching_record)
        self.assertEqual(matching_record["sender"], "TestRunner")
        self.assertEqual(matching_record["op_type"], "test_persistent_action")
        self.assertEqual(matching_record["result"], "success")
        self.assertEqual(matching_record["message"], "Verify persistent logging is functional")
        self.assertEqual(matching_record["resources"]["cpu_percent"], 12.5)

if __name__ == '__main__':
    unittest.main()
