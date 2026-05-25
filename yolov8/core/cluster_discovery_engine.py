#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
集群节点探测引擎 v1
────────────────────
功能：
  1. 广播 UDP 心跳，宣告本机的存在（主动发现模式）
  2. 监听局域网内其他节点的心跳广播，自动注册/更新对端信息
  3. 采集本机实时负载（CPU、内存、GPU 温度/占用率）
  4. 超时未收到心跳的对端自动标记为 OFFLINE

线程安全：所有读写操作通过 threading.Lock 进行保护。
GUI 调用：通过 ClusterDiscoveryThread (QThread) 驱动，
         状态变化通过 Qt 信号推送，控件不需要轮询。
"""

import json
import platform
import socket
import threading
import time
import uuid
from dataclasses import dataclass, asdict, field
from typing import Dict, Optional

from PySide6.QtCore import QThread, Signal

from yolov8.utils.common.standardized_logger import get_logger

logger = get_logger(__name__)

# ─────────────────────────
BROADCAST_PORT    = 57421
BROADCAST_INTERVAL = 3.0     # 秒
TIMEOUT_THRESHOLD  = 10.0    # 超过多少秒没收到心跳 → OFFLINE


# ─────────────────────────────────────────────────────────────────
# 节点数据结构
# ─────────────────────────────────────────────────────────────────
@dataclass
class NodeInfo:
    node_id:    str
    hostname:   str
    ip:         str
    platform:   str
    gpu_name:   str             # "N/A" 如果没有 GPU
    cpu_pct:    float = 0.0
    mem_pct:    float = 0.0
    gpu_pct:    float = 0.0     # GPU 利用率
    gpu_temp:   float = 0.0     # 摄氏度
    gpu_mem_used: float = 0.0   # GB
    gpu_mem_total: float = 0.0  # GB
    last_seen:  float = field(default_factory=time.time)
    status:     str = "ONLINE"  # ONLINE / OFFLINE

    def update_from_dict(self, d: dict):
        for k in ("hostname", "ip", "platform", "gpu_name",
                  "cpu_pct", "mem_pct", "gpu_pct", "gpu_temp",
                  "gpu_mem_used", "gpu_mem_total"):
            if k in d:
                setattr(self, k, d[k])
        self.last_seen = time.time()
        self.status = "ONLINE"


# ─────────────────────────────────────────────────────────────────
# 本机信息采集
# ─────────────────────────────────────────────────────────────────
def _collect_local_stats() -> dict:
    """采集本机实时负载信息（无错误阻断）"""
    try:
        import psutil
        cpu_pct = psutil.cpu_percent(interval=None)
        mem_pct = psutil.virtual_memory().percent
    except Exception as exc:
        logger.debug("[Cluster] psutil local stats unavailable: %s", exc, exc_info=True)
        cpu_pct = mem_pct = 0.0

    gpu_name = "N/A"
    gpu_pct = gpu_temp = gpu_mem_used = gpu_mem_total = 0.0

    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        gpu_name      = pynvml.nvmlDeviceGetName(h)
        if isinstance(gpu_name, bytes):
            gpu_name = gpu_name.decode()
        util          = pynvml.nvmlDeviceGetUtilizationRates(h)
        gpu_pct       = float(util.gpu)
        gpu_temp      = float(pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU))
        mem_info      = pynvml.nvmlDeviceGetMemoryInfo(h)
        gpu_mem_used  = mem_info.used  / 1024 ** 3
        gpu_mem_total = mem_info.total / 1024 ** 3
    except Exception as exc:
        logger.debug("[Cluster] NVML GPU stats unavailable: %s", exc, exc_info=True)
    return {
        "cpu_pct": cpu_pct,
        "mem_pct": mem_pct,
        "gpu_name": gpu_name,
        "gpu_pct": gpu_pct,
        "gpu_temp": gpu_temp,
        "gpu_mem_used": round(gpu_mem_used, 2),
        "gpu_mem_total": round(gpu_mem_total, 2),
    }


def _get_local_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


# ─────────────────────────────────────────────────────────────────
# 集群探测核心
# ─────────────────────────────────────────────────────────────────
class ClusterDiscoveryEngine:
    """
    局域网集群节点广播/监听引擎
    非 Qt 类，可在普通线程中使用。
    """

    def __init__(self):
        self.node_id  = str(uuid.uuid4())[:8]
        self.hostname = socket.gethostname()
        self.ip       = _get_local_ip()
        self.platform = platform.system()
        self._nodes: Dict[str, NodeInfo] = {}
        self._lock   = threading.Lock()
        self._stop   = threading.Event()

        # 自身节点信息
        stats = _collect_local_stats()
        self._self_info = NodeInfo(
            node_id=self.node_id, hostname=self.hostname,
            ip=self.ip, platform=self.platform,
            gpu_name=stats.get("gpu_name", "N/A"),
        )
        self._self_info.update_from_dict(stats)
        with self._lock:
            self._nodes[self.node_id] = self._self_info

    # ── 对外只读
    def get_nodes(self) -> Dict[str, dict]:
        with self._lock:
            return {nid: asdict(n) for nid, n in self._nodes.items()}

    def stop(self):
        self._stop.set()

    # ── 广播线程：每隔 BROADCAST_INTERVAL 秒发一次 UDP 心跳
    def _broadcast_loop(self):
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        except OSError as e:
            logger.error(f"[Cluster] 广播 socket 创建失败: {e}")
            return
        try:
            while not self._stop.is_set():
                stats = _collect_local_stats()
                with self._lock:
                    self._self_info.update_from_dict(stats)

                payload = json.dumps({
                    "node_id":  self.node_id,
                    "hostname": self.hostname,
                    "ip":       self.ip,
                    "platform": self.platform,
                    **stats,
                }).encode()
                try:
                    sock.sendto(payload, ("<broadcast>", BROADCAST_PORT))
                except Exception as e:
                    logger.debug(f"[Cluster] 广播发送失败: {e}")
                time.sleep(BROADCAST_INTERVAL)
        finally:
            sock.close()

    # ── 监听线程：接收其他节点的广播并更新注册表
    def _listen_loop(self):
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        except OSError as e:
            logger.error(f"[Cluster] 监听 socket 创建失败: {e}")
            return
        try:
            sock.bind(("", BROADCAST_PORT))
            sock.settimeout(2.0)
            while not self._stop.is_set():
                try:
                    data, addr = sock.recvfrom(4096)
                    msg = json.loads(data.decode())
                    nid = msg.get("node_id")
                    if not nid or nid == self.node_id:
                        continue
                    with self._lock:
                        if nid not in self._nodes:
                            self._nodes[nid] = NodeInfo(
                                node_id=nid,
                                hostname=msg.get("hostname", addr[0]),
                                ip=addr[0],
                                platform=msg.get("platform", "Unknown"),
                                gpu_name=msg.get("gpu_name", "N/A"),
                            )
                            logger.info(f"[Cluster] 发现新节点: {msg.get('hostname')} ({addr[0]})")
                        self._nodes[nid].update_from_dict({**msg, "ip": addr[0]})
                except socket.timeout as _:
                    pass  # 超时属于正常，继续循环
                except json.JSONDecodeError as _:
                    logger.debug("[Cluster] ignored malformed heartbeat packet")
                    pass  # 忽略格式错误包
        except OSError as e:
            logger.error(f"[Cluster] 监听端口绑定失败: {e}")
        finally:
            sock.close()

    # ── 超时清理线程
    def _timeout_loop(self):
        while not self._stop.is_set():
            now = time.time()
            with self._lock:
                for nid, node in self._nodes.items():
                    if nid == self.node_id:
                        continue
                    if now - node.last_seen > TIMEOUT_THRESHOLD:
                        if node.status != "OFFLINE":
                            node.status = "OFFLINE"
                            logger.info(f"[Cluster] 节点下线: {node.hostname}")
            time.sleep(3.0)

    def start_background(self):
        threading.Thread(target=self._broadcast_loop, daemon=True, name="cluster-bcast").start()
        threading.Thread(target=self._listen_loop,    daemon=True, name="cluster-listen").start()
        threading.Thread(target=self._timeout_loop,   daemon=True, name="cluster-timeout").start()
        logger.info(f"[Cluster] 集群探测引擎已启动 | 本机: {self.hostname} ({self.ip})")


# ─────────────────────────────────────────────────────────────────
# QThread 包装（定时推送最新节点列表至 GUI）
# ─────────────────────────────────────────────────────────────────
class ClusterDiscoveryThread(QThread):
    """每隔 refresh_ms 向 GUI 推送一次节点列表快照"""

    nodes_updated = Signal(dict)   # {node_id: dict}

    def __init__(self, engine: ClusterDiscoveryEngine, refresh_ms: int = 2000, parent=None):
        super().__init__(parent)
        self.engine     = engine
        self.refresh_ms = refresh_ms
        self._running   = True

    def run(self):
        while self._running:
            self.nodes_updated.emit(self.engine.get_nodes())
            self.msleep(self.refresh_ms)

    def stop(self):
        self._running = False
        self.quit()
        self.wait(2000)
