#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分布式集群管理器 (Cluster Manager)
实现局域网内的节点自动发现、健康监测与多机任务均衡。
"""

import socket
import threading
import json
import time
from typing import Dict, Any, Optional
from yolov8.utils.common.event_bus import event_bus
from yolov8.utils.common.standardized_logger import get_logger
from yolov8.utils.security import security_layer

logger = get_logger(__name__)


class ClusterManager:
    """视觉计算集群控制中枢"""

    def __init__(self, port: int = 50051, node_name: str = "node-auto"):
        self.port = port
        self.node_name = node_name
        self.nodes: Dict[str, Any] = {}  # ip -> {name, load, last_seen}
        self.running = False
        self._lock = threading.Lock()

        # 组播/广播配置
        self.discovery_addr = "<broadcast>"
        self.discovery_port = port + 1

    def start(self):
        """启动集群发现与通信"""
        if self.running:
            return
        self.running = True

        # 启动发现监听 (UDP)
        self.discovery_thread = threading.Thread(
            target=self._discovery_loop, daemon=True
        )
        self.discovery_thread.start()

        # 启动心跳广播 (UDP)
        self.heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop, daemon=True
        )
        self.heartbeat_thread.start()

        logger.info(f"🌐 Cluster Manager started on node: {self.node_name}")

    def _heartbeat_loop(self):
        """周期性广播本节点状态"""
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)

        while self.running:
            try:
                # 获取当前负载 (Mock 实现)
                from yolov8.core.resource_arbiter import resource_arbiter

                load = resource_arbiter._get_hardware_load()

                msg = {
                    "type": "HEARTBEAT",
                    "node_name": self.node_name,
                    "load": load,
                    "timestamp": time.time(),
                }

                # ✅ 工业级全栈：强制安全签名
                signed_data = security_layer.sign_message(msg)
                data = json.dumps(signed_data).encode("utf-8")
                sock.sendto(data, (self.discovery_addr, self.discovery_port))
            except Exception as e:
                logger.debug(f"Heartbeat send failed: {e}")
            time.sleep(2.0)

    def _discovery_loop(self):
        """监听局域网内其他节点的心跳"""
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind(("", self.discovery_port))
        sock.settimeout(1.0)

        while self.running:
            try:
                data, addr = sock.recvfrom(1024)
                ip = addr[0]
                raw_msg = json.loads(data.decode("utf-8"))

                # ✅ 工业级全栈：验证消息合法性
                msg = security_layer.verify_message(raw_msg)
                if not msg:
                    # 签名校验失败，可能是未授权节点或被篡改
                    continue

                if msg.get("node_name") == self.node_name:
                    continue

                with self._lock:
                    is_new = ip not in self.nodes
                    self.nodes[ip] = {
                        "name": msg.get("node_name"),
                        "load": msg.get("load"),
                        "last_seen": time.time(),
                    }
                    if is_new:
                        logger.info(
                            f"✨ New cluster node discovered: {msg.get('node_name')} ({ip})"
                        )
                        event_bus.publish(
                            "CLUSTER_NODE_JOIN",
                            {"ip": ip, "name": msg.get("node_name")},
                        )
            except socket.timeout:
                continue
            except Exception as e:
                if self.running:
                    logger.error(f"Discovery error: {e}")
                else:
                    break

        # 🔴 [品控级防漏修复] 退出循环时必须闭合套接字释放句柄
        try:
            sock.close()
        except Exception as exc:
            logger.debug(f"cluster discovery socket close failed: {exc}", exc_info=True)

    def get_best_offload_node(self) -> Optional[str]:
        """获取当前集群中负载最低的远程节点"""
        with self._lock:
            now = time.time()
            valid_nodes = {
                ip: info
                for ip, info in self.nodes.items()
                if now - info["last_seen"] < 10.0
            }

            if not valid_nodes:
                return None

            # 按负载排序 (VRAM 优先)
            sorted_nodes = sorted(
                valid_nodes.items(), key=lambda x: x[1]["load"].get("vram", 1.0)
            )
            return sorted_nodes[0][0]  # 返回最闲节点的 IP

    def request_offload(self, task_id: str, stream_url: str):
        """向远程节点发起任务卸载请求 (仿真)"""
        target_ip = self.get_best_offload_node()
        if not target_ip:
            logger.warning("No available cluster nodes for offloading.")
            return False

        logger.info(f"🚀 Offloading task {task_id} to node {target_ip}...")
        # 此处在生产中会通过 gRPC/HTTP 调用远程节点的部署接口
        event_bus.publish(
            "CLUSTER_TASK_OFFLOADED",
            {"task_id": task_id, "target": target_ip, "stream": stream_url},
        )
        return True

    def stop(self):
        """🔴 深化：停止集群管理器，安全回收监听端口与心跳线程"""
        if not self.running:
            return
        self.running = False
        logger.info(f"🛑 Cluster Manager stopping on node: {self.node_name}")

        # 线程因 timeout = 1.0 机制能在 1 秒内自然解除阻塞退出
        if hasattr(self, "discovery_thread"):
            self.discovery_thread.join(timeout=1.5)
        if hasattr(self, "heartbeat_thread"):
            self.heartbeat_thread.join(timeout=1.5)


# 单例
cluster_manager = ClusterManager()
