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
import socket
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlparse

from yolov8.utils.common.event_bus import event_bus

logger = logging.getLogger(__name__)

# OPC-UA 库可选导入
try:
    from asyncua.sync import Client as _AsyncuaClient

    _ASYNCUA_AVAILABLE = True
    _BACKEND = "asyncua"
except ImportError:
    _ASYNCUA_AVAILABLE = False
    try:
        from opcua import Client as _OpcuaClient  # type: ignore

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
    # 尝试点号分隔路径解析以防传入的是普通嵌套 dict
    try:
        parts = key.split(".")
        val = cfg
        for p in parts:
            if isinstance(val, dict):
                val = val.get(p)
            elif hasattr(val, "get"):
                val = val.get(p)
            else:
                val = None
                break
        if val is not None:
            return val
    except Exception as exc:
        logger.debug("Nested OPC-UA config lookup failed for %s: %s", key, exc)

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

    endpoint: str = ""
    namespace: str = ""
    timeout_sec: float = 0.0
    reconnect_sec: float = 5.0  # 断线重连最小间隔
    reconnect_max_sec: float = 60.0  # 断线重连最大间隔
    security_mode: str = "None"  # None / Sign / SignAndEncrypt
    username: Optional[str] = None
    password: Optional[str] = None
    retry_delay_sec: float = 0.05

    @classmethod
    def from_config(cls, cfg=None) -> "OPCUAConfig":
        if cfg is None:
            cfg = _load_unified_config()
        return cls(
            endpoint=str(_cfg_get(cfg, "opcua.endpoint", "YOLOV8_OPCUA_ENDPOINT", "")),
            namespace=str(
                _cfg_get(cfg, "opcua.namespace", "YOLOV8_OPCUA_NAMESPACE", "")
            ),
            timeout_sec=_cfg_float(
                cfg, "opcua.timeout_sec", "YOLOV8_OPCUA_TIMEOUT_SEC"
            ),
            reconnect_sec=_cfg_float(
                cfg, "opcua.reconnect_sec", "YOLOV8_OPCUA_RECONNECT_SEC", 5.0
            ),
            reconnect_max_sec=_cfg_float(
                cfg, "opcua.reconnect_max_sec", "YOLOV8_OPCUA_RECONNECT_MAX_SEC", 60.0
            ),
            security_mode=str(
                _cfg_get(
                    cfg, "opcua.security_mode", "YOLOV8_OPCUA_SECURITY_MODE", "None"
                )
            ),
            username=_cfg_get(cfg, "opcua.username", "YOLOV8_OPCUA_USERNAME", None)
            or None,
            password=_cfg_get(cfg, "opcua.password", "YOLOV8_OPCUA_PASSWORD", None)
            or None,
            retry_delay_sec=_cfg_float(
                cfg, "opcua.retry_delay_sec", "YOLOV8_OPCUA_RETRY_DELAY_SEC", 0.05
            ),
        )


# ── 节点订阅记录 ─────────────────────────────────────────────────────────────


@dataclass
class _Subscription:
    node_id: str
    callback: Callable[[Any], None]
    sub_obj: Any = field(default=None, repr=False)
    handle: Any = field(default=None, repr=False)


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
        self._cfg = cfg
        self._config = OPCUAConfig.from_config(cfg)
        if endpoint:
            self._config.endpoint = endpoint

        self._client: Any = None
        self._lock = threading.RLock()
        self._status_lock = threading.Lock()
        self._connected = False
        self._subscriptions: Dict[str, _Subscription] = {}
        self._sub_callbacks: Dict[str, Callable[[Any], None]] = {}
        self._subscriptions_registry: Dict[str, tuple] = {}

        # 异步队列写入机制
        import queue

        max_q = int(
            _cfg_get(
                self._cfg, "opcua.max_queue_size", "YOLOV8_OPCUA_MAX_QUEUE_SIZE", 1000
            )
        )
        self._task_queue = queue.Queue(maxsize=max_q)
        self._write_thread: Optional[threading.Thread] = None
        self._stop_write = threading.Event()

        # 自动重连与指数退避
        self._reconnect_thread: Optional[threading.Thread] = None
        self._stop_reconnect = threading.Event()
        self._reconnect_attempts = 0

        # 掉线缓冲 (Offline Buffer) - 本地磁盘持久化
        from yolov8.utils.persistent_buffer import PersistentBuffer

        self._offline_buffer = PersistentBuffer(
            key_prefix="opcua", cfg=cfg, filename="offline_buffer_opcua.jsonl"
        )

        # 心跳包线程管理
        self._heartbeat_thread: Optional[threading.Thread] = None
        self._stop_heartbeat = threading.Event()

        logger.info(
            f"[OPCUAClient] 初始化完成 | backend={_BACKEND} | "
            f"endpoint={self._config.endpoint}"
        )

    # ------------------------------------------------------------------
    # 连接管理
    # ------------------------------------------------------------------

    def _preflight_tcp_endpoint(self) -> None:
        timeout_sec = float(self._config.timeout_sec or 0.0)
        if timeout_sec <= 0:
            return
        parsed = urlparse(self._config.endpoint)
        host = parsed.hostname
        port = parsed.port
        if not host or port is None:
            return
        with socket.create_connection((host, port), timeout=timeout_sec):
            return

    def connect(self, block: bool = True) -> bool:
        """
        建立 OPC-UA 连接并启动后台写入守护线程。

        Args:
            block: 是否阻塞式连接。若为 False，则在后台线程中异步发起连接。

        Returns:
            True = 连接成功（或异步拉起已提交），False = 连接失败
        """
        if not block:
            threading.Thread(
                target=self.connect, args=(True,), daemon=True, name="OPCUAAsyncConnect"
            ).start()
            return True

        if _BACKEND == "none":
            logger.warning("[OPCUAClient] OPC-UA 库未安装，connect() 跳过")
            return False

        with self._status_lock:
            if self._connected:
                return True

        # 在任何锁外部执行耗时的网络连接，绝不卡死主线程
        client = None
        try:
            self._preflight_tcp_endpoint()
            if _BACKEND == "asyncua":
                client = _AsyncuaClient(
                    self._config.endpoint,
                    timeout=self._config.timeout_sec,
                )
                if self._config.username:
                    client.set_user(self._config.username)
                    client.set_password(self._config.password or "")
                client.connect()
            elif _BACKEND == "opcua":
                client = _OpcuaClient(self._config.endpoint)
                client.connect()

            # 连接成功，获取状态锁更新连接标记
            with self._status_lock:
                self._client = client
                self._connected = True
                self._reconnect_attempts = 0  # 成功后归零

            # 启动守护线程，这不包含长耗时网络 IO，可在共享重入锁内安全执行
            with self._lock:
                # 启动后台写入守护线程
                if self._write_thread is None or not self._write_thread.is_alive():
                    self._stop_write.clear()
                    self._write_thread = threading.Thread(
                        target=self._write_loop,
                        name="OPCUAWriteWorker",
                        daemon=True,
                    )
                    self._write_thread.start()

                # 启动心跳包线程（如果配置了 node）
                heartbeat_node = _cfg_get(
                    self._cfg,
                    "opcua.heartbeat_node",
                    "YOLOV8_OPCUA_HEARTBEAT_NODE",
                    None,
                )
                if heartbeat_node:
                    if (
                        self._heartbeat_thread is None
                        or not self._heartbeat_thread.is_alive()
                    ):
                        self._stop_heartbeat.clear()
                        self._heartbeat_thread = threading.Thread(
                            target=self._heartbeat_loop,
                            args=(str(heartbeat_node),),
                            name="OPCUAHeartbeat",
                            daemon=True,
                        )
                        self._heartbeat_thread.start()

                # 重新恢复先前注册的所有订阅
                self._restore_subscriptions()

            logger.info(
                f"[OPCUAClient] ✅ 已连接: {self._config.endpoint}，异步写入队列就绪。"
            )
            event_bus.publish(
                "SYSTEM_OP",
                {
                    "action": "OPCUA_STATUS",
                    "status": "connected",
                    "message": f"OPCUA Gateway: Connected to OPC-UA endpoint {self._config.endpoint}.",
                    "params": {"endpoint": self._config.endpoint},
                },
                sender="OPCUAGateway",
            )
            return True
        except Exception as exc:
            logger.error(f"[OPCUAClient] 连接失败: {exc}")
            with self._status_lock:
                self._client = None
                self._connected = False
            event_bus.publish(
                "SYSTEM_OP",
                {
                    "action": "OPCUA_STATUS",
                    "status": "disconnected",
                    "message": f"OPCUA Gateway: Disconnected or connection failed: {exc}",
                    "params": {"endpoint": self._config.endpoint, "error": str(exc)},
                },
                sender="OPCUAGateway",
            )
            return False

    def disconnect(self) -> None:
        """断开连接并释放资源（清理写线程）。"""
        self._stop_reconnect.set()
        self._stop_write.set()
        self._stop_heartbeat.set()
        if hasattr(self, "_task_queue"):
            # 投递 None 哨兵以快速解锁后台消费线程的 get 挂起
            self._task_queue.put(None)

        client_to_disconnect = None
        with self._status_lock:
            client_to_disconnect = self._client
            self._client = None
            self._connected = False

        if client_to_disconnect:
            try:
                client_to_disconnect.disconnect()
            except Exception as exc:
                logger.warning("Failed to disconnect OPC-UA client cleanly: %s", exc)
        logger.info("[OPCUAClient] 已断开连接")

    def is_connected(self) -> bool:
        with self._status_lock:
            return self._connected

    def start_auto_reconnect(self) -> None:
        """启动后台自动重连线程（断线后每 reconnect_sec 秒重试）。"""
        self._stop_reconnect.clear()
        if self._reconnect_thread is not None and self._reconnect_thread.is_alive():
            return
        self._reconnect_thread = threading.Thread(
            target=self._reconnect_loop,
            name="OPCUAReconnect",
            daemon=True,
        )
        self._reconnect_thread.start()
        logger.info("[OPCUAClient] 自动重连线程已启动")

    def stop_auto_reconnect(self) -> None:
        """停止后台自动重连，不中断当前已建立的连接。"""
        self._stop_reconnect.set()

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
            if not self.is_connected() or self._client is None:
                logger.debug(f"[OPCUAClient] read_node 跳过（未连接）: {node_id}")
                return None
            try:
                node = self._client.get_node(node_id)
                val = node.get_value()
                logger.debug(f"[OPCUAClient] 读取 {node_id} = {val}")
                return val
            except Exception as exc:
                logger.error(f"[OPCUAClient] 读取节点失败 {node_id}: {exc}")
                with self._status_lock:
                    self._connected = False
                return None

    def _execute_write_node_sync(self, node_id: str, value: Any) -> bool:
        """内部同步写入方法，由后台工作线程或强制同步参数调用。"""
        with self._lock:
            if not self.is_connected() or self._client is None:
                logger.debug(
                    f"[OPCUAClient] _execute_write_node_sync 跳过（未连接）: {node_id}={value}"
                )
                return False
            try:
                node = self._client.get_node(node_id)
                node.set_value(value)
                logger.debug(f"[OPCUAClient] (同步写入) {node_id} = {value}")
                return True
            except Exception as exc:
                logger.error(f"[OPCUAClient] (同步写入) 节点失败 {node_id}: {exc}")
                with self._status_lock:
                    self._connected = False
                return False

    def _put_task(self, task: Dict[str, Any]) -> bool:
        """非阻塞安全入队，若队列已满则丢弃最老的一条任务以保证推理主线程永不卡死"""
        import queue

        try:
            self._task_queue.put_nowait(task)
            return True
        except queue.Full:
            try:
                from yolov8.utils.common.event_bus import event_bus

                event_bus.publish(
                    "PROTOCOL_BACKPRESSURE",
                    {
                        "protocol": "opcua",
                        "max_size": self._task_queue.maxsize,
                        "endpoint": self._config.endpoint,
                        "message": "OPC-UA write queue is full. Oldest task has been discarded due to backpressure.",
                    },
                    sender="OPCUAClient",
                )
            except Exception as exc:
                logger.debug("Failed to publish OPC-UA backpressure event: %s", exc)
            logger.warning(
                "[OPCUAClient] 写入队列已满，正在抛弃最老任务（触发 Backpressure 警报）"
            )

            try:
                # 丢弃队列头部的最老任务，不阻塞
                self._task_queue.get_nowait()
            except queue.Empty:
                logger.debug("OPC-UA write queue drained before oldest task could be discarded")
            try:
                self._task_queue.put_nowait(task)
                return True
            except queue.Full:
                logger.error("OPC-UA write task was dropped because the queue remained full")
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

        # 始终投递到后台队列，避免磁盘 I/O 阻塞主推理线程
        return self._put_task({"type": "single", "node_id": node_id, "value": value})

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

        # 始终投递到后台队列，避免磁盘 I/O 阻塞主推理线程
        queued = self._put_task({"type": "batch", "pairs": pairs})
        return {nid: queued for nid in pairs}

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
            # 记录到订阅注册表，以备后续网络重连自愈
            self._subscriptions_registry[node_id] = (callback, period_ms)

            if not self._connected or self._client is None:
                logger.warning(
                    f"[OPCUAClient] subscribe 暂存到注册表（未连接，待重连自愈）: {node_id}"
                )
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
            self._subscriptions_registry.pop(node_id, None)
            sub_obj = self._subscriptions.pop(node_id, None)
            self._sub_callbacks.pop(node_id, None)
            if sub_obj:
                try:
                    sub_obj.sub_obj.unsubscribe(sub_obj.handle)
                    sub_obj.sub_obj.delete()
                except Exception as exc:
                    logger.warning("Failed to remove OPC-UA subscription %s: %s", node_id, exc)

    def _restore_subscriptions(self) -> None:
        """断开连接并重新连接后，自动重新建立订阅关联。"""
        with self._lock:
            if not self._subscriptions_registry:
                return
            logger.info(
                f"[OPCUAClient] 检测到网络重连，开始尝试自愈恢复 {len(self._subscriptions_registry)} 个先前注册的节点订阅..."
            )

            # 清理旧的底层订阅引用，以便重新建立连接
            self._subscriptions.clear()

            # 临时把注册表克隆出来，然后调底层订阅
            registry = dict(self._subscriptions_registry)

            for node_id, (callback, period_ms) in registry.items():
                try:
                    # 重新执行底层订阅建立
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
                    logger.info(f"[OPCUAClient] 订阅已重新自愈激活: {node_id}")
                except Exception as exc:
                    logger.error(
                        f"[OPCUAClient] 重新自愈订阅节点 {node_id} 失败: {exc}"
                    )

    # ------------------------------------------------------------------
    # 内部：自动重连与写入守护循环
    # ------------------------------------------------------------------

    def _write_loop(self) -> None:
        """从队列中提取写入动作，在后台线程中执行真正的 OPC-UA 网络读写。"""
        logger.info("[OPCUAClient] 后台异步写入 Worker 线程已启动")
        import queue

        while not self._stop_write.is_set():
            try:
                # 优先排空掉线缓冲区里的任务
                if self.is_connected():
                    with self._lock:
                        buffer_tasks = self._offline_buffer.read_all()

                    if buffer_tasks:
                        logger.info(
                            f"[OPCUAClient] 重新连接成功，开始补发掉线缓冲区内 {len(buffer_tasks)} 个任务..."
                        )
                        failed_index = -1
                        for idx, t in enumerate(buffer_tasks):
                            if self._stop_write.is_set():
                                failed_index = idx
                                break

                            if not self.is_connected():
                                failed_index = idx
                                break

                            t_type = t.get("type")
                            success = False
                            if t_type == "single":
                                success = self._execute_write_node_sync(
                                    t["node_id"], t["value"]
                                )
                            elif t_type == "batch":
                                success = True
                                for nid, val in t["pairs"].items():
                                    if not self._execute_write_node_sync(nid, val):
                                        success = False
                                        break

                            if not success:
                                failed_index = idx
                                break

                            # 补发间隔流控，降低工控网络瞬时过载（不足三）
                            time.sleep(self._config.retry_delay_sec)

                        # 同步写回未发出的任务到持久化缓存中
                        with self._lock:
                            if failed_index == -1:
                                self._offline_buffer.clear()
                            else:
                                remaining_tasks = buffer_tasks[failed_index:]
                                self._offline_buffer.write_all(remaining_tasks)
                                logger.warning(
                                    f"[OPCUAClient] 补发过程中网络发生二次中断。未成功发送的 {len(remaining_tasks)} 个任务已安全写回掉线缓存区。"
                                )

                # 以超时阻塞方式获取队列任务，防止在空闲时无谓死循环
                queue_timeout = 1.0
                if self._cfg:
                    try:
                        queue_timeout = float(
                            _cfg_get(
                                self._cfg,
                                "opcua.queue_timeout_sec",
                                "YOLOV8_OPCUA_QUEUE_TIMEOUT_SEC",
                                1.0,
                            )
                        )
                    except Exception as exc:
                        logger.warning("Invalid OPC-UA queue timeout; using default: %s", exc)
                try:
                    task = self._task_queue.get(timeout=queue_timeout)
                except queue.Empty:
                    continue

                if task is None:
                    break

                # 掉线状态下，后台工作线程负责写掉线磁盘缓存，绝不阻塞主推理线程（缺陷一）
                if not self.is_connected():
                    with self._lock:
                        self._offline_buffer.append(task)
                    logger.debug("[OPCUAClient] 后台线程暂存掉线任务至持久化缓存")
                    self._task_queue.task_done()
                    continue

                t_type = task.get("type")
                success = False
                if t_type == "single":
                    node_id = task["node_id"]
                    value = task["value"]
                    success = self._execute_write_node_sync(node_id, value)
                elif t_type == "batch":
                    pairs = task["pairs"]
                    success = True
                    for node_id, value in pairs.items():
                        if not self._execute_write_node_sync(node_id, value):
                            success = False
                            break

                if not success:
                    with self._lock:
                        self._offline_buffer.append(task)
                    logger.warning("[OPCUAClient] 后台写入失败，暂存至持久化缓存")

                self._task_queue.task_done()
            except Exception as exc:
                logger.error(f"[OPCUAClient] 异步写入 Worker 发生异常: {exc}")
        logger.info("[OPCUAClient] 后台异步写入 Worker 线程已退出")

    def _reconnect_loop(self) -> None:
        logger.info("[OPCUAClient] 自动重连循环已启动")
        base_sec = max(2.0, self._config.reconnect_sec)
        max_sec = max(base_sec, self._config.reconnect_max_sec)

        exp_base = 2.0
        jitter_ratio = 0.2
        check_interval = 2.0
        if self._cfg:
            try:
                exp_base = float(
                    _cfg_get(
                        self._cfg,
                        "opcua.reconnect_exp_base",
                        "YOLOV8_OPCUA_RECONNECT_EXP_BASE",
                        2.0,
                    )
                )
                jitter_ratio = float(
                    _cfg_get(
                        self._cfg,
                        "opcua.reconnect_jitter_ratio",
                        "YOLOV8_OPCUA_RECONNECT_JITTER_RATIO",
                        0.2,
                    )
                )
                check_interval = float(
                    _cfg_get(
                        self._cfg,
                        "opcua.reconnect_check_interval_sec",
                        "YOLOV8_OPCUA_RECONNECT_CHECK_INTERVAL_SEC",
                        2.0,
                    )
                )
            except Exception as exc:
                logger.warning("Invalid OPC-UA reconnect configuration; using defaults: %s", exc)

        while not self._stop_reconnect.is_set():
            with self._status_lock:
                connected = self._connected
                attempts = self._reconnect_attempts

            if not connected:
                import random

                wait = min(base_sec * (exp_base**attempts), max_sec)
                jitter = wait * random.uniform(0.0, jitter_ratio)  # noqa: S311 - retry jitter
                wait_sec = round(wait + jitter, 1)

                logger.info(
                    f"[OPCUAClient] 检测到连接断开，将在 {wait_sec}s 后进行第 {attempts + 1} 次重连..."
                )
                event_bus.publish(
                    "SYSTEM_OP",
                    {
                        "action": "OPCUA_RECONNECT_ATTEMPT",
                        "status": "reconnecting",
                        "message": f"OPCUA Gateway: Attempting reconnect {attempts + 1} in {wait_sec}s.",
                        "params": {
                            "attempt": attempts + 1,
                            "wait_sec": wait_sec,
                            "endpoint": self._config.endpoint,
                        },
                    },
                    sender="OPCUAGateway",
                )

                deadline = time.monotonic() + wait_sec
                while time.monotonic() < deadline and not self._stop_reconnect.is_set():
                    time.sleep(0.5)

                if self._stop_reconnect.is_set():
                    break

                logger.info("[OPCUAClient] 开始尝试重新连接 OPC-UA...")
                with self._status_lock:
                    self._reconnect_attempts += 1
                self.connect()
            else:
                time.sleep(check_interval)
        logger.info("[OPCUAClient] 自动重连循环已退出")

    def _heartbeat_loop(self, node_id: str) -> None:
        logger.info(f"[OPCUAClient] 后台心跳线程已启动，目标节点: {node_id}")
        interval = 5.0
        if self._cfg:
            try:
                interval = float(
                    _cfg_get(
                        self._cfg,
                        "opcua.heartbeat_interval_sec",
                        "YOLOV8_OPCUA_HEARTBEAT_INTERVAL_SEC",
                        5.0,
                    )
                )
            except Exception as exc:
                logger.warning("Invalid OPC-UA heartbeat interval; using default: %s", exc)

        val = 0
        while not self._stop_heartbeat.is_set():
            if self.is_connected():
                val = (val + 1) % 65535
                self._execute_write_node_sync(node_id, val)

            deadline = time.monotonic() + interval
            while time.monotonic() < deadline and not self._stop_heartbeat.is_set():
                time.sleep(0.5)
        logger.info("[OPCUAClient] 后台心跳线程已退出")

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
        支持字符提取写入：若映射键名以 '_ocr' 结尾，则写入该类别对应的文本内容。

        Args:
            detections: YOLO 检测结果列表，每项含 class_name / conf / count
            node_map:   类名 → 节点ID 的映射，如 {"no_helmet": "ns=2;i=1001", "license_plate_ocr": "ns=2;s=PlateText"}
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
            if cls_name.endswith("_ocr"):
                # 获取真实的类别名称，例如 "license_plate"
                base_cls = cls_name[:-4]
                # 在结果列表中找到第一个对应类别且有识别文字的记录
                ocr_value = ""
                for det in detections:
                    if det.get("class_name") == base_cls and "ocr_text" in det:
                        ocr_value = det["ocr_text"]
                        break
                pairs[node_id] = ocr_value
            else:
                pairs[node_id] = count_map.get(cls_name, 0)

        if pairs:
            self.write_batch(pairs, sync=sync)


__all__ = ["OPCUAClient", "OPCUAConfig"]
