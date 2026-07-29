#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
双节点高可用 Failover 故障漂移仿真演示
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
功能：
  1. 在本地分别绑定 127.0.0.1:57422 (Worker A) 和 127.0.0.2:57422 (Worker B) 两个从机节点。
  2. 模拟 Master 节点的 ClusterHAController，在不同的场景下执行自动化高可用漂移：
     - 场景一：初始分配。寻找最空闲的健康节点（分配给 Worker A）。
     - 场景二：Worker A 物理掉线故障。任务在秒级自动漂移接管到 Worker B。
     - 场景三：Worker B GPU 超温熔断规避。模拟 Worker B 超温（90°C），而 Worker A 恢复上线，任务自动重平衡漂移回 Worker A。
  3. 全程通过配置与日志输出进行演示，不依赖真实硬件。
"""

import os
import sys
import time
import socket
import logging
from typing import Dict
from unittest.mock import patch

# 动态将项目根目录添加至 sys.path，保证在各种执行路径下均能正确导入包
project_root = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from yolov8.core.cluster_task_engine import ClusterWorkerServer, TaskSpec, _send_msg  # noqa: E402
from yolov8.core.cluster_ha_manager import ClusterHAController  # noqa: E402
from yolov8.utils.common.event_bus import event_bus  # noqa: E402

# 配置全局日志格式，使输出极其显眼清晰
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s"
)
logger = logging.getLogger("FailoverDemo")


# 1. 提供一个轻量级的 Worker 推理流 Mock，避免拉起 YOLO 导致显存和流卡死问题
def mock_run_inference(self, spec: TaskSpec, conn: socket.socket):
    logger.info(
        f"  ↳ [{self._bind_host}] [Worker] 推理线程启动：正在为任务 {spec.task_id} 传输模拟心跳与检测流..."
    )
    frame_count = 0
    while self._current_task == spec.task_id:
        frame_count += 1
        payload = {
            "type": "result",
            "task_id": spec.task_id,
            "frame": frame_count,
            "num_detections": 1,
            "classes": ["person"],
            "fps_hint": 30.0,
        }
        try:
            _send_msg(conn, payload, sign=True)
        except Exception:
            break
        time.sleep(0.5)
    logger.info(f"  ↳ [{self._bind_host}] [Worker] 推理线程已停止：任务 {spec.task_id}")


# 打桩替换原始的 YOLO 运行推理方法
ClusterWorkerServer._run_inference = mock_run_inference


class ClusterSimulation:
    def __init__(self):
        self.worker_a = None
        self.worker_b = None
        self.ha_controller = None

        # 模拟集群的监测数据
        self.mock_nodes_state: Dict[str, dict] = {
            "node_a": {
                "ip": "127.0.0.1",
                "hostname": "Worker-A",
                "status": "ONLINE",
                "cpu_pct": 15.0,
                "gpu_pct": 10.0,
                "gpu_temp": 55.0,
            },
            "node_b": {
                "ip": "127.0.0.2",
                "hostname": "Worker-B",
                "status": "ONLINE",
                "cpu_pct": 30.0,
                "gpu_pct": 20.0,
                "gpu_temp": 60.0,
            },
        }

    def start_worker_a(self):
        self.worker_a = ClusterWorkerServer(bind_host="127.0.0.1", task_port=57422)
        self.worker_a.start_background()
        self.mock_nodes_state["node_a"]["status"] = "ONLINE"
        logger.info("🟢 Worker A (127.0.0.1:57422) 已启动上线")

    def stop_worker_a(self):
        if self.worker_a:
            self.worker_a.stop()
            self.worker_a = None
        self.mock_nodes_state["node_a"]["status"] = "OFFLINE"
        logger.info("🔴 Worker A (127.0.0.1:57422) 模拟掉线关闭")

    def start_worker_b(self):
        self.worker_b = ClusterWorkerServer(bind_host="127.0.0.2", task_port=57422)
        self.worker_b.start_background()
        self.mock_nodes_state["node_b"]["status"] = "ONLINE"
        logger.info("🟢 Worker B (127.0.0.2:57422) 已启动上线")

    def stop_worker_b(self):
        if self.worker_b:
            self.worker_b.stop()
            self.worker_b = None
        self.mock_nodes_state["node_b"]["status"] = "OFFLINE"
        logger.info("🔴 Worker B (127.0.0.2:57422) 模拟掉线关闭")

    def get_mock_nodes(self):
        return self.mock_nodes_state

    def run_simulation(self):
        logger.info("================================━━━━━━━━━━━━━━━━━━━━━━━━")
        logger.info("🎬 开始双节点高可用自动 Failover 漂移演练仿真演示")
        logger.info("================================━━━━━━━━━━━━━━━━━━━━━━━━")

        # 1. 启动两节点 Worker 服务
        self.start_worker_a()
        self.start_worker_b()

        # 2. 构造并配置 HA 控制器
        self.ha_controller = ClusterHAController.instance()
        # 将重分配冷却设为 1.0 秒以加速演示，心跳检测频率也调快
        self.ha_controller._reassign_cooldown = 1.0
        self.ha_controller._check_interval = 1.0
        self.ha_controller._max_gpu_temp_limit = 85.0

        # 对 HA 控制器的节点探测接口打桩，改用本模拟的状态变量
        patcher = patch.object(
            self.ha_controller.discovery, "get_nodes", side_effect=self.get_mock_nodes
        )
        patcher.start()

        # 监听集群变更事件，并将其实时打印出来
        def on_event_fired(event):
            logger.info(
                f"🔔 [EventBus 广播] 集群拓扑变更通知：{event.payload.get('msg', '')} | 详情: {event.payload}"
            )

        event_bus.subscribe(
            "SELF_HEALING_DISK_CLEANUP", on_event_fired
        )  # 作审计捕获参考

        # 3. 注册流检测任务（此时尚未分配任何节点）
        spec = TaskSpec(
            task_id="rtsp_cam_flow_01",
            source="rtsp://dummy-ip/stream0",
            model_path="dummy.pt",
            device="0",  # 需要使用 GPU
        )
        self.ha_controller.register_task(spec)

        # 4. 启动 HA 定时检查循环
        self.ha_controller.start()

        # ── 场景一：初始分配 ──
        logger.info(
            "\n--- [场景一] 初始分配：HA 引擎根据负载（A最空闲）自动分配任务 ---"
        )
        time.sleep(3.0)  # 让其自动运行 3 次 HA Checks

        # ── 场景二：Worker A 故障 ──
        logger.info(
            "\n--- [场景二] 节点故障：Worker A 掉线，任务自动漂移至 Worker B ---"
        )
        self.stop_worker_a()
        time.sleep(3.0)  # 等待触发漂移

        # ── 场景三：硬件温度过高规避，原节点重启恢复 ──
        logger.info(
            "\n--- [场景三] 温度规避：Worker B 超温，Worker A 重新上线，任务自动漂回 A ---"
        )
        logger.info("ℹ️ 模拟：Worker B 显卡超温负载报警 (当前温度 = 90.0°C)")
        self.mock_nodes_state["node_b"]["gpu_temp"] = 90.0

        logger.info("ℹ️ 模拟：Worker A 故障排除并重新上线启动 (当前温度 = 55.0°C)")
        self.start_worker_a()

        time.sleep(3.0)  # 等待触发避让与漂移

        # ── 场景四：演示收尾，清理线程 ──
        logger.info("\n--- [演练结束] 清理所有模拟线程与 Worker 实例 ---")
        self.ha_controller.stop()
        self.stop_worker_a()
        self.stop_worker_b()
        patcher.stop()
        logger.info("🎉 双节点高可用 Failover 漂移演练顺利结束！")
        logger.info("================================━━━━━━━━━━━━━━━━━━━━━━━━")


if __name__ == "__main__":
    sim = ClusterSimulation()
    sim.run_simulation()
