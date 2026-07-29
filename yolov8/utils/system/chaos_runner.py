#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
混沌工程运行器 (Chaos Runner)
自动化故障注入与鲁棒性压测引擎。
"""

import random
import time
from typing import List
from yolov8.utils.common.event_bus import event_bus

class ChaosRunner:
    """混沌工程故障注入引擎"""
    
    def __init__(self):
        self.active_faults: List[str] = []
        self.is_running = False

    def inject_sensor_loss(self, loss_rate: float = 0.2):
        """模拟传感器丢失 (20% 帧丢弃)"""
        self.active_faults.append("sensor_loss")
        event_bus.publish("CHAOS_FAULT", {
            "type": "sensor_loss",
            "rate": loss_rate,
            "msg": f"🔥 Chaos: Simulating {loss_rate*100}% sensor frame drop"
        }, sender="ChaosRunner")

    def inject_network_lag(self, delay_ms: int = 500):
        """模拟网络延迟"""
        self.active_faults.append("network_lag")
        event_bus.publish("CHAOS_FAULT", {
            "type": "network_lag",
            "delay": delay_ms,
            "msg": f"🔥 Chaos: Injecting {delay_ms}ms network latency"
        }, sender="ChaosRunner")

    def inject_memory_spike(self, spike_mb: int = 1024):
        """模拟内存激增"""
        self.active_faults.append("memory_spike")
        # 实际逻辑中会分配大块内存
        event_bus.publish("CHAOS_FAULT", {
            "type": "memory_spike",
            "size_mb": spike_mb,
            "msg": f"🔥 Chaos: Allocating {spike_mb}MB memory spike"
        }, sender="ChaosRunner")

    def inject_node_kill(self, target_module: str = "vlm_manager"):
        """模拟关键模块崩溃"""
        self.active_faults.append("node_kill")
        event_bus.publish("CHAOS_FAULT", {
            "type": "node_kill",
            "target": target_module,
            "msg": f"🔥 Chaos: Killing module {target_module}"
        }, sender="ChaosRunner")

    def run_chaos_scenario(self, duration_sec: int = 60):
        """执行混沌场景 (随机注入多种故障)"""
        self.is_running = True
        start_time = time.time()
        
        while time.time() - start_time < duration_sec and self.is_running:
            fault_type = random.choice(  # noqa: S311 - chaos simulation
                ["sensor_loss", "network_lag", "memory_spike"]
            )
            
            if fault_type == "sensor_loss":
                self.inject_sensor_loss(random.uniform(0.1, 0.3))  # noqa: S311 - simulation
            elif fault_type == "network_lag":
                self.inject_network_lag(random.randint(200, 800))  # noqa: S311 - simulation
            elif fault_type == "memory_spike":
                self.inject_memory_spike(random.randint(512, 2048))  # noqa: S311 - simulation
                
            time.sleep(random.uniform(5, 15))  # noqa: S311 - simulation pacing
            
        self.is_running = False
        event_bus.publish("CHAOS_STATUS", {"action": "scenario_complete"}, sender="ChaosRunner")

    def stop_chaos(self):
        """停止混沌注入"""
        self.is_running = False
        self.active_faults.clear()
