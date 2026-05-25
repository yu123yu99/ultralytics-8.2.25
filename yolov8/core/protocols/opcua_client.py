#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolov8/core/protocols/opcua_client.py — OPC-UA 工业协议客户端

职责：
  - 作为 OPC-UA 客户端接入西门子、倍福等支持 OPC-UA 的高端 PLC / SCADA 系统
  - 支持节点读取（Read）、写入（Write）、订阅（Subscribe）三种访问模式
  - 将 YOLO 检测结果/告警状态作为 OPC-UA 节点值实时写入 PLC 点表
  - 通过订阅模式反向接收 PLC 的远程指令（如停机、模式切换）
  - 全程异步化，不阻塞推理主线程

对比已有协议：
  - Modbus-TCP：面向底层老设备（线圈/寄存器模型）
  - MQTT：面向物联网后端（发布/订阅消息）
  - OPC-UA（本模块）：面向高端 PLC/SCADA（节点树/订阅模型，工业 4.0 标准）

依赖安装::

    pip install asyncua          # 或 pip install opcua （同步版本）

使用示例::

    client = OPCUAClient(
        endpoint="opc.tcp://192.168.1.100:4840",
        namespace="urn:factory:plc",
    )
    if client.connect():
        # 写入告警状态到 PLC 节点
        client.write_node("ns=2;i=1001", 1)

        # 读取节点值
        val = client.read_node("ns=2;i=1002")

        # 订阅节点变化
        client.subscribe("ns=2;i=1003", callback=lambda v: print(f"PLC→AI: {v}"))

        client.disconnect()

严禁引入任何 Qt/GUI 依赖。
"""
from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

# OPC-UA 库可选导入
try:
    from asyncua.sync import Client as _AsyncuaClient, ua
    _ASYNCUA_AVAILABLE = True
    _BACKEND = "asyncua"
except ImportError:
    _ASYNCUA_AVAILABLE = False
    try:
        from opcua import Client as _OpcuaClient, ua   # type: ignore
        _OPCUA_AVAILABLE = True
        _BACKEND = "opcua"
    except ImportError:
        _OPCUA_AVAILABLE = False
        _BACKEND = "none"

if _BACKEND == "none":
    logger.debug("OPC-UA backend is not installed; OPC-UA calls will be skipped.")


def _load_unified_config():
    try:
        from yolov8.utils.common.env_config import get_config_manager

        return get_config_manager()
    except Exception as exc:
        logger.debug("[OPCUAConfig] unified config unavailable: %s", exc, exc_info=True)
        return None


def _cfg_get(cfg, key: str, env_key: str, default=None):
    env_value = os.getenv(env_key)
    if env_value not in (None, ""):
        return env_value
    if cfg is None:
        return default
    try:
        return cfg.get(key, default=default)
    except TypeError:
        try:
            return cfg.get(key, default)
        except Exception as exc:
            logger.debug("[OPCUAConfig] failed reading %s: %s", key, exc, exc_info=True)
            return default
    except Exception as exc:
        logger.debug("[OPCUAConfig] failed reading %s: %s", key, exc, exc_info=True)
        return default


def _cfg_float(cfg, key: str, env_key: str, default: float = 0.0) -> float:
    value = _cfg_get(cfg, key, env_key, default)
    try:
        return float(value)
    except (TypeError, ValueError):
        logger.warning("[OPCUAConfig] invalid numeric value for %s: %r", key, value)
        return default


# ── 连接配置 ─────────────────────────────────────────────────────────────────

@dataclass
class OPCUAConfig:
    """OPC-UA 连接配置（全部从 config.yaml 读取）。"""
    endpoint      : str   = ""
    namespace     : str   = ""
    timeout_sec   : float = 0.0
    reconnect_sec : float = 0.0   # 断线重连间隔
    security_mode : str   = "None"  # None / Sign / SignAndEncrypt
    username      : Optional[str] = None
    password      : Optional[str] = None

    @classmethod
    def from_config(cls, cfg=None) -> "OPCUAConfig":
        if cfg is None:
            cfg = _load_unified_config()
        return cls(
            endpoint      = str(_cfg_get(cfg, "opcua.endpoint",      "YOLOV8_OPCUA_ENDPOINT",      "")),
            namespace     = str(_cfg_get(cfg, "opcua.namespace",     "YOLOV8_OPCUA_NAMESPACE",     "")),
            timeout_sec   = _cfg_float(cfg, "opcua.timeout_sec",     "YOLOV8_OPCUA_TIMEOUT_SEC"),
            reconnect_sec = _cfg_float(cfg, "opcua.reconnect_sec",   "YOLOV8_OPCUA_RECONNECT_SEC"),
            security_mode = str(_cfg_get(cfg, "opcua.security_mode", "YOLOV8_OPCUA_SECURITY_MODE", "None")),
            username      = _cfg_get(cfg, "opcua.username",          "YOLOV8_OPCUA_USERNAME",      None) or None,
            password      = _cfg_get(cfg, "opcua.password",          "YOLOV8_OPCUA_PASSWORD",      None) or None,
        )


# ── 节点订阅记录 ─────────────────────────────────────────────────────────────

@dataclass
class _Subscription:
    node_id  : str
    callback : Callable[[Any], None]
    sub_obj  : Any = field(default=None, repr=False)
    handle   : Any = field(default=None, repr=False)


# ── 订阅处理器（asyncua 回调接口）────────────────────────────────────────────

class _DataChangeHandler:
    """asyncua 的 DataChange 回调处理器。"""
    def __init__(self, callbacks: Dict[str, Callable[[Any], None]]) -> None:
        self._callbacks = callbacks

    def datachange_notification(self, node, val, data):  # noqa
        try:
            node_id = str(node.nodeid)
            if node_id in self._callbacks:
                self._callbacks[node_id](val)
        except Exception as exc:
            logger.debug(f"[OPCUAClient] DataChange 回调异常: {exc}")


# ── OPC-UA 客户端主体 ─────────────────────────────────────────────────────────

class OPCUAClient:
    """
    OPC-UA 同步客户端封装（线程安全，单例友好）。

    支持：
      - 连接 / 断开 / 自动重连
      - 读/写单个节点
      - 订阅节点数据变更（DataChange）
      - 批量写入（适用于每帧检测结果推送）
    """

    _instance: Optional["OPCUAClient"] = None
    _inst_lock = threading.Lock()

    @classmethod
    def instance(cls, **kwargs) -> "OPCUAClient":
        with cls._inst_lock:
            if cls._instance is None:
                cls._instance = cls(**kwargs)
            return cls._instance

    def __init__(self, cfg=None, endpoint: Optional[str] = None) -> None:
        self._cfg    = cfg
        self._config = OPCUAConfig.from_config(cfg)
        if endpoint:
            self._config.endpoint = endpoint

        self._client: Any = None
        self._lock   = threading.Lock()
        self._connected = False
        self._subscriptions: Dict[str, _Subscription] = {}
        self._sub_callbacks: Dict[str, Callable[[Any], None]] = {}

        # 异步队列写入机制
        import queue
        self._task_queue = queue.Queue()
        self._write_thread: Optional[threading.Thread] = None
        self._stop_write   = threading.Event()

        # 自动重连
        self._reconnect_thread: Optional[threading.Thread] = None
        self._stop_reconnect   = threading.Event()

        logger.info(
            f"[OPCUAClient] 初始化完成 | backend={_BACKEND} | "
            f"endpoint={self._config.endpoint}"
        )

    # ------------------------------------------------------------------
    # 连接管理
    # ------------------------------------------------------------------

    def connect(self) -> bool:
        """
        建立 OPC-UA 连接并启动后台写入守护线程。

        Returns:
            True = 连接成功，False = 连接失败（模块降级运行）
        """
        if _BACKEND == "none":
            logger.warning("[OPCUAClient] OPC-UA 库未安装，connect() 跳过")
            return False

        with self._lock:
            if self._connected:
                return True
            try:
                if _BACKEND == "asyncua":
                    self._client = _AsyncuaClient(
                        self._config.endpoint,
                        timeout=self._config.timeout_sec,
                    )
                    if self._config.username:
                        self._client.set_user(self._config.username)
                        self._client.set_password(self._config.password or "")
                    self._client.connect()
                elif _BACKEND == "opcua":
                    self._client = _OpcuaClient(self._config.endpoint)
                    self._client.connect()

                self._connected = True

                # 启动后台写入守护线程
                self._stop_write.clear()
                self._write_thread = threading.Thread(
                    target=self._write_loop,
                    name="OPCUAWriteWorker",
                    daemon=True,
                )
                self._write_thread.start()

                logger.info(
                    f"[OPCUAClient] ✅ 已连接: {self._config.endpoint}，异步写入队列就绪。"
                )
                return True
            except Exception as exc:
                logger.error(f"[OPCUAClient] 连接失败: {exc}")
                self._client    = None
                self._connected = False
                return False

    def disconnect(self) -> None:
        """断开连接并释放资源（清理写线程）。"""
        self._stop_reconnect.set()
        self._stop_write.set()
        if hasattr(self, "_task_queue"):
            # 投递 None 哨兵以快速解锁后台消费线程的 get 挂起
            self._task_queue.put(None)

        with self._lock:
            if self._client and self._connected:
                try:
                    self._client.disconnect()
                except Exception:
                    pass
            self._client    = None
            self._connected = False
        logger.info("[OPCUAClient] 已断开连接")

    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    def start_auto_reconnect(self) -> None:
        """启动后台自动重连线程（断线后每 reconnect_sec 秒重试）。"""
        self._stop_reconnect.clear()
        self._reconnect_thread = threading.Thread(
            target=self._reconnect_loop,
            name="OPCUAReconnect",
            daemon=True,
        )
        self._reconnect_thread.start()
        logger.info("[OPCUAClient] 自动重连线程已启动")

    # ------------------------------------------------------------------
    # 节点读写
    # ------------------------------------------------------------------

    def read_node(self, node_id: str) -> Optional[Any]:
        """
        读取 OPC-UA 节点值。

        Args:
            node_id: 节点 ID 字符串，如 "ns=2;i=1001" 或 "ns=2;s=温度"

        Returns:
            节点值（Python 原生类型），失败返回 None
        """
        with self._lock:
            if not self._connected or self._client is None:
                logger.debug(f"[OPCUAClient] read_node 跳过（未连接）: {node_id}")
                return None
            try:
                node = self._client.get_node(node_id)
                val  = node.get_value()
                logger.debug(f"[OPCUAClient] 读取 {node_id} = {val}")
                return val
            except Exception as exc:
                logger.error(f"[OPCUAClient] 读取节点失败 {node_id}: {exc}")
                self._connected = False
                return None

    def _execute_write_node_sync(self, node_id: str, value: Any) -> bool:
        """内部同步写入方法，由后台工作线程或强制同步参数调用。"""
        with self._lock:
            if not self._connected or self._client is None:
                logger.debug(f"[OPCUAClient] _execute_write_node_sync 跳过（未连接）: {node_id}={value}")
                return False
            try:
                node = self._client.get_node(node_id)
                node.set_value(value)
                logger.debug(f"[OPCUAClient] (同步写入) {node_id} = {value}")
                return True
            except Exception as exc:
                logger.error(f"[OPCUAClient] (同步写入) 节点失败 {node_id}: {exc}")
                self._connected = False
                return False

    def write_node(self, node_id: str, value: Any, sync: bool = False) -> bool:
        """
        写入 OPC-UA 节点值（默认异步队列化，不阻塞主推理线程）。

        Args:
            node_id: 节点 ID 字符串
            value:   要写入的值（int / float / bool / str）
            sync:    是否强制同步写入

        Returns:
            True = 写入成功（如果是异步模式，则表示成功入队）
        """
        if sync:
            return self._execute_write_node_sync(node_id, value)

        if _BACKEND == "none":
            return False

        self._task_queue.put({"type": "single", "node_id": node_id, "value": value})
        return True

    def write_batch(self, pairs: Dict[str, Any], sync: bool = False) -> Dict[str, bool]:
        """
        批量写入节点值（默认异步队列化）。

        Args:
            pairs: {node_id: value} 字典
            sync:  是否强制同步写入

        Returns:
            {node_id: success} 字典
        """
        if sync:
            results = {}
            for node_id, value in pairs.items():
                results[node_id] = self._execute_write_node_sync(node_id, value)
            return results

        if _BACKEND == "none":
            return {nid: False for nid in pairs}

        self._task_queue.put({"type": "batch", "pairs": pairs})
        return {nid: True for nid in pairs}

    # ------------------------------------------------------------------
    # 节点订阅
    # ------------------------------------------------------------------

    def subscribe(
        self,
        node_id: str,
        callback: Callable[[Any], None],
        period_ms: int = 500,
    ) -> bool:
        """
        订阅节点数据变更（当 PLC 端节点值变化时回调 callback）。

        Args:
            node_id:   节点 ID 字符串
            callback:  接收新值的回调函数 callback(value)
            period_ms: 采样周期（毫秒）

        Returns:
            True = 订阅成功
        """
        if _BACKEND == "none":
            return False
        with self._lock:
            if not self._connected or self._client is None:
                logger.warning(f"[OPCUAClient] subscribe 跳过（未连接）: {node_id}")
                return False
            try:
                self._sub_callbacks[node_id] = callback
                handler = _DataChangeHandler(self._sub_callbacks)
                sub = self._client.create_subscription(period_ms, handler)
                node = self._client.get_node(node_id)
                handle = sub.subscribe_data_change(node)

                self._subscriptions[node_id] = _Subscription(
                    node_id=node_id,
                    callback=callback,
                    sub_obj=sub,
                    handle=handle,
                )
                logger.info(
                    f"[OPCUAClient] ✅ 已订阅节点: {node_id} (period={period_ms}ms)"
                )
                return True
            except Exception as exc:
                logger.error(f"[OPCUAClient] 订阅失败 {node_id}: {exc}")
                return False

    def unsubscribe(self, node_id: str) -> None:
        """取消订阅。"""
        with self._lock:
            sub_obj = self._subscriptions.pop(node_id, None)
            self._sub_callbacks.pop(node_id, None)
            if sub_obj:
                try:
                    sub_obj.sub_obj.unsubscribe(sub_obj.handle)
                    sub_obj.sub_obj.delete()
                except Exception:
                    pass

    # ------------------------------------------------------------------
    # 内部：自动重连与写入守护循环
    # ------------------------------------------------------------------

    def _write_loop(self) -> None:
        """从队列中提取写入动作，在后台线程中执行真正的 OPC-UA 网络读写。"""
        logger.info("[OPCUAClient] 后台异步写入 Worker 线程已启动")
        while not self._stop_write.is_set():
            try:
                task = self._task_queue.get()
                if task is None:
                    break

                t_type = task.get("type")
                if t_type == "single":
                    node_id = task["node_id"]
                    value = task["value"]
                    self._execute_write_node_sync(node_id, value)
                elif t_type == "batch":
                    pairs = task["pairs"]
                    for node_id, value in pairs.items():
                        self._execute_write_node_sync(node_id, value)

                self._task_queue.task_done()
            except Exception as exc:
                logger.error(f"[OPCUAClient] 异步写入 Worker 发生异常: {exc}")
        logger.info("[OPCUAClient] 后台异步写入 Worker 线程已退出")

    def _reconnect_loop(self) -> None:
        logger.info("[OPCUAClient] 自动重连循环已启动")
        while not self._stop_reconnect.is_set():
            time.sleep(self._config.reconnect_sec)
            if self._stop_reconnect.is_set():
                break
            with self._lock:
                connected = self._connected
            if not connected:
                logger.info("[OPCUAClient] 尝试重连...")
                self.connect()
        logger.info("[OPCUAClient] 自动重连循环已退出")

    # ------------------------------------------------------------------
    # 工业辅助：将 YOLO 检测结果推送到 PLC 点表
    # ------------------------------------------------------------------

    def push_detection_result(
        self,
        detections: List[dict],
        node_map: Dict[str, str],
        cam_id: int = 0,
        sync: bool = False,
    ) -> None:
        """
        将 YOLO 检测结果映射到 OPC-UA 节点并批量写入（默认异步队列化）。

        Args:
            detections: YOLO 检测结果列表，每项含 class_name / conf / count
            node_map:   类名 → 节点ID 的映射，如 {"no_helmet": "ns=2;i=1001"}
            cam_id:     摄像头 ID（写入对应节点时可用于区分来源）
            sync:       是否强制同步写入
        """
        # 统计各类目标数量
        count_map: Dict[str, int] = {}
        for det in detections:
            cls = det.get("class_name", "")
            count_map[cls] = count_map.get(cls, 0) + 1

        # 按映射表批量写入
        pairs: Dict[str, Any] = {}
        for cls_name, node_id in node_map.items():
            pairs[node_id] = count_map.get(cls_name, 0)

        if pairs:
            self.write_batch(pairs, sync=sync)


__all__ = ["OPCUAClient", "OPCUAConfig"]
