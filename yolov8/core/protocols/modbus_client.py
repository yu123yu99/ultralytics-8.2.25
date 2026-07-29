#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Modbus-TCP 工业通信客户端 (ModbusTCPClient)
由核心业务层维护 — 严禁引入任何 GUI/Qt 依赖

职责：
  - 连接远端 PLC / 变频器 / 仪表等 Modbus-TCP 从站
  - 支持读取线圈 (FC01)、离散量输入 (FC02)、保持寄存器 (FC03)、输入寄存器 (FC04)
  - 支持写单个线圈 (FC05)、写单个寄存器 (FC06)、写多个寄存器 (FC16)
  - 全部操作带超时与重连机制
  - 支持 pymodbus（优先）或底层 socket 手动帧格式（降级）

依赖（可选）：
  pip install pymodbus==3.6.9
"""
from __future__ import annotations

import logging
import socket
import struct
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from yolov8.core.protocol_runtime_config import modbus_defaults
from yolov8.utils.common.event_bus import event_bus

logger = logging.getLogger(__name__)

# Modbus 异常码到错误信息映射
_MB_EXCEPTIONS: Dict[int, str] = {
    0x01: "非法功能码",
    0x02: "非法数据地址",
    0x03: "非法数据值",
    0x04: "从站设备故障",
    0x05: "已确认（长操作等待）",
    0x06: "从站设备忙",
    0x08: "内存奇偶错误",
    0x0A: "网关路径不可用",
    0x0B: "网关目标未响应",
}


def _load_unified_config():
    try:
        from yolov8.utils.common.env_config import get_config_manager
        return get_config_manager()
    except Exception:
        return None


class ModbusError(RuntimeError):
    """Modbus 协议层错误。"""


class ModbusTCPClient:
    """
    Modbus-TCP 客户端，支持 pymodbus 和纯 Socket 双后端。

    使用示例::

        client = ModbusTCPClient(host="192.168.1.200", port=502, unit_id=1)
        client.connect()

        regs = client.read_holding_registers(address=0, count=10)
        print(regs)   # [val0, val1, ..., val9]

        client.write_single_register(address=40, value=1500)
        client.close()
    """

    def __init__(
        self,
        host: str = "",
        port: int = 0,
        unit_id: int = 0,
        timeout: float = 0.0,
        auto_reconnect: bool = True,
        cfg: Any = None,
    ) -> None:
        defaults = modbus_defaults(cfg)
        self.host = host or defaults.get("host", "")
        self.port = int(port or defaults.get("port", 0))
        self.unit_id = int(unit_id or defaults.get("unit_id", 1))
        self.timeout = float(timeout or defaults.get("timeout_sec", 0.0))
        self.auto_reconnect = auto_reconnect
        self._cfg = cfg

        self._lock = threading.Lock()
        self._transaction_id = 0
        self._sock: Optional[socket.socket] = None
        self._connected = False
        self._backend = "socket"   # 'pymodbus' or 'socket'
        self._pm_client = None

        # 状态回调（GUI 可注册）
        self._on_status: Optional[Callable[[str], None]] = None

        self.reconnect_base_sec = 5.0
        self.reconnect_max_sec = 60.0
        self.reconnect_exp_base = 2.0
        self.reconnect_jitter_ratio = 0.2
        self.reconnect_check_interval_sec = 2.0
        self.queue_timeout_sec = 1.0
        self.retries = 2
        self.retry_delay_sec = 0.05
        self.max_queue_size = 1000

        cm = cfg if cfg is not None else _load_unified_config()
        if cm:
            try:
                self.reconnect_base_sec = float(cm.get("modbus.reconnect_sec", 5.0))
                self.reconnect_max_sec = float(cm.get("modbus.reconnect_max_sec", 60.0))
                self.reconnect_exp_base = float(cm.get("modbus.reconnect_exp_base", 2.0))
                self.reconnect_jitter_ratio = float(cm.get("modbus.reconnect_jitter_ratio", 0.2))
                self.reconnect_check_interval_sec = float(cm.get("modbus.reconnect_check_interval_sec", 2.0))
                self.queue_timeout_sec = float(cm.get("modbus.queue_timeout_sec", 1.0))
                self.retries = int(cm.get("modbus.retries", 2))
                self.retry_delay_sec = float(cm.get("modbus.retry_delay_sec", 0.05))
                self.max_queue_size = int(cm.get("modbus.max_queue_size", 1000))
            except Exception as exc:
                logger.warning("Invalid Modbus runtime configuration; using defaults: %s", exc)

        # 异步队列写入机制
        import queue
        self._task_queue = queue.Queue(maxsize=self.max_queue_size)
        self._write_thread: Optional[threading.Thread] = None
        self._stop_write   = threading.Event()

        # 自动重连与指数退避
        self._reconnect_thread: Optional[threading.Thread] = None
        self._stop_reconnect   = threading.Event()
        self._reconnect_attempts = 0

        # 掉线缓冲 (Offline Buffer) - 本地磁盘持久化
        from yolov8.utils.persistent_buffer import PersistentBuffer
        self._offline_buffer = PersistentBuffer(
            key_prefix="modbus",
            cfg=cfg,
            filename="offline_buffer_modbus.jsonl"
        )

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------

    def connect(self) -> bool:
        """建立连接，优先尝试 pymodbus，失败则降级为原生 socket。"""
        with self._lock:
            ok = self._connect_inner()
            if ok:
                self._reconnect_attempts = 0
                
                # 启动异步写入 Worker 线程
                if self._write_thread is None or not self._write_thread.is_alive():
                    self._stop_write.clear()
                    self._write_thread = threading.Thread(
                        target=self._write_loop,
                        name="ModbusWriteWorker",
                        daemon=True,
                    )
                    self._write_thread.start()
                
                # 启动后台自动重连线程
                if self.auto_reconnect:
                    if self._reconnect_thread is None or not self._reconnect_thread.is_alive():
                        self._stop_reconnect.clear()
                        self._reconnect_thread = threading.Thread(
                            target=self._reconnect_loop,
                            name="ModbusReconnect",
                            daemon=True,
                        )
                        self._reconnect_thread.start()
            return ok

    def close(self) -> None:
        self._stop_reconnect.set()
        self._stop_write.set()
        if hasattr(self, "_task_queue"):
            self._task_queue.put(None)
            
        with self._lock:
            self._close_inner()

    @property
    def is_connected(self) -> bool:
        return self._connected

    def register_status_callback(self, cb: Callable[[str], None]) -> None:
        self._on_status = cb

    # ── 读操作 ────────────────────────────────────────────────────────────

    def read_coils(self, address: int, count: int = 1) -> List[bool]:
        """FC01：读线圈状态。返回 bool 列表。"""
        return self._read(0x01, address, count, bool_mode=True)

    def read_discrete_inputs(self, address: int, count: int = 1) -> List[bool]:
        """FC02：读离散量输入。"""
        return self._read(0x02, address, count, bool_mode=True)

    def read_holding_registers(self, address: int, count: int = 1) -> List[int]:
        """FC03：读保持寄存器。返回 int 列表（16-bit unsigned）。"""
        return self._read(0x03, address, count, bool_mode=False)

    def read_input_registers(self, address: int, count: int = 1) -> List[int]:
        """FC04：读输入寄存器。"""
        return self._read(0x04, address, count, bool_mode=False)

    def _put_task(self, task: Dict[str, Any]) -> bool:
        """非阻塞安全入队，若队列已满则丢弃最老的一条任务以保证推理主线程永不卡死"""
        import queue
        try:
            self._task_queue.put_nowait(task)
            return True
        except queue.Full:
            try:
                event_bus.publish("PROTOCOL_BACKPRESSURE", {
                    "protocol": "modbus",
                    "max_size": self._task_queue.maxsize,
                    "host": self.host,
                    "port": self.port,
                    "message": "Modbus write queue is full. Oldest task has been discarded due to backpressure."
                }, sender="ModbusTCPClient")
            except Exception as exc:
                logger.debug("Failed to publish Modbus backpressure event: %s", exc)
            logger.warning("[ModbusTCPClient] 写入队列已满，正在抛弃最老任务（触发 Backpressure 警报）")

            try:
                # 丢弃队列头部的最老任务，不阻塞
                self._task_queue.get_nowait()
            except queue.Empty:
                logger.debug("Modbus write queue drained before oldest task could be discarded")
            try:
                self._task_queue.put_nowait(task)
                return True
            except queue.Full:
                logger.error("Modbus write task was dropped because the queue remained full")
                return False

    # ── 写操作 ────────────────────────────────────────────────────────────

    def write_single_coil(self, address: int, value: bool, sync: bool = False) -> bool:
        """FC05：写单个线圈。"""
        if sync:
            return self._write_single(0x05, address, 0xFF00 if value else 0x0000)

        # 始终投递到后台队列以避免磁盘 I/O 阻塞主线程
        return self._put_task({"type": "single_coil", "address": address, "value": value})

    def write_single_register(self, address: int, value: int, sync: bool = False) -> bool:
        """FC06：写单个保持寄存器。"""
        if sync:
            return self._write_single(0x06, address, value & 0xFFFF)

        # 始终投递到后台队列以避免磁盘 I/O 阻塞主线程
        return self._put_task({"type": "single_register", "address": address, "value": value})

    def write_multiple_registers(self, address: int, values: List[int], sync: bool = False) -> bool:
        """FC16：写多个保持寄存器。"""
        if sync:
            if self._backend == "pymodbus" and self._pm_client:
                return self._pm_write_multi(address, values)
            return self._raw_write_multi(address, values)

        # 始终投递到后台队列以避免磁盘 I/O 阻塞主线程
        return self._put_task({"type": "multi_registers", "address": address, "values": values})

    def write_multiple_coils(self, address: int, values: List[bool], sync: bool = False) -> bool:
        """FC15：写多个线圈。"""
        if sync:
            if self._backend == "pymodbus" and self._pm_client:
                return self._pm_write_multi_coils(address, values)
            return self._raw_write_multi_coils(address, values)

        # 始终投递到后台队列以避免磁盘 I/O 阻塞主线程
        return self._put_task({"type": "multi_coils", "address": address, "values": values})

    # ------------------------------------------------------------------
    # 内部连接逻辑
    # ------------------------------------------------------------------

    def _connect_inner(self) -> bool:
        self._close_inner()
        # 优先尝试 pymodbus
        try:
            from pymodbus.client import ModbusTcpClient as PM
            self._pm_client = PM(
                host=self.host, port=self.port,
                timeout=self.timeout, retries=self.retries,
            )
            ok = self._pm_client.connect()
            if ok:
                self._backend = "pymodbus"
                self._connected = True
                self._notify(f"✅ Modbus-TCP 已连接（pymodbus）→ {self.host}:{self.port}")
                event_bus.publish("SYSTEM_OP", {
                    "action": "MODBUS_STATUS",
                    "status": "connected",
                    "message": f"Modbus Gateway: Connected to Modbus device at {self.host}:{self.port} (backend: pymodbus)",
                    "params": {"host": self.host, "port": self.port, "backend": "pymodbus"}
                }, sender="ModbusGateway")
                return True
        except ImportError:
            logger.debug("[ModbusTCP] pymodbus 未安装，降级为原生 socket")
        except Exception as exc:
            logger.debug(f"[ModbusTCP] pymodbus 连接失败: {exc}，降级")

        # 降级：原生 socket
        try:
            self._sock = socket.create_connection(
                (self.host, self.port), timeout=self.timeout
            )
            self._sock.settimeout(self.timeout)
            self._backend = "socket"
            self._connected = True
            self._notify(f"✅ Modbus-TCP 已连接（socket）→ {self.host}:{self.port}")
            event_bus.publish("SYSTEM_OP", {
                "action": "MODBUS_STATUS",
                "status": "connected",
                "message": f"Modbus Gateway: Connected to Modbus device at {self.host}:{self.port} (backend: socket)",
                "params": {"host": self.host, "port": self.port, "backend": "socket"}
            }, sender="ModbusGateway")
            return True
        except Exception as exc:
            self._connected = False
            self._notify(f"❌ Modbus-TCP 连接失败: {exc}")
            logger.error(f"[ModbusTCP] 连接失败: {exc}")
            event_bus.publish("SYSTEM_OP", {
                "action": "MODBUS_STATUS",
                "status": "disconnected",
                "message": f"Modbus Gateway: Disconnected or connection failed: {exc}",
                "params": {"host": self.host, "port": self.port, "error": str(exc)}
            }, sender="ModbusGateway")
            return False

    def _close_inner(self) -> None:
        if self._pm_client:
            try:
                self._pm_client.close()
            except Exception as exc:
                logger.warning("Failed to close pymodbus client: %s", exc)
            self._pm_client = None
        if self._sock:
            try:
                self._sock.close()
            except OSError as exc:
                logger.warning("Failed to close Modbus socket: %s", exc)
            self._sock = None
        self._connected = False

    def _ensure_connected(self) -> bool:
        if self._connected:
            return True
        # 若开启了自动重连，则由后台异步重连线程处理，同步调用直接快速失败避免阻塞推理
        if self.auto_reconnect:
            return False
        return self._connect_inner()

    # ------------------------------------------------------------------
    # 内部读写实现（pymodbus 后端）
    # ------------------------------------------------------------------

    def _read(self, fc: int, address: int, count: int, bool_mode: bool):
        with self._lock:
            if not self._ensure_connected():
                return []
            if self._backend == "pymodbus":
                return self._pm_read(fc, address, count, bool_mode)
            return self._raw_read(fc, address, count, bool_mode)

    def _pm_read(self, fc: int, address: int, count: int, bool_mode: bool):
        try:
            fn_map = {
                0x01: self._pm_client.read_coils,
                0x02: self._pm_client.read_discrete_inputs,
                0x03: self._pm_client.read_holding_registers,
                0x04: self._pm_client.read_input_registers,
            }
            resp = fn_map[fc](address, count, slave=self.unit_id)
            if resp.isError():
                raise ModbusError(f"FC{fc:02X} 读取失败: {resp}")
            if bool_mode:
                return list(resp.bits[:count])
            return list(resp.registers[:count])
        except Exception as exc:
            logger.error(f"[ModbusTCP] pymodbus 读取失败: {exc}")
            self._connected = False
            return []

    def _pm_write_multi(self, address: int, values: List[int]) -> bool:
        try:
            resp = self._pm_client.write_registers(address, values, slave=self.unit_id)
            return not resp.isError()
        except Exception as exc:
            logger.error(f"[ModbusTCP] pymodbus 写多寄存器失败: {exc}")
            self._connected = False
            return False

    def _pm_write_multi_coils(self, address: int, values: List[bool]) -> bool:
        try:
            resp = self._pm_client.write_coils(address, [bool(v) for v in values], slave=self.unit_id)
            return not resp.isError()
        except Exception as exc:
            logger.error(f"[ModbusTCP] pymodbus 写多线圈失败: {exc}")
            self._connected = False
            return False

    # ------------------------------------------------------------------
    # 内部读写实现（原生 socket + MBAP 帧手动构造）
    # ------------------------------------------------------------------

    def _next_tid(self) -> int:
        self._transaction_id = (self._transaction_id + 1) & 0xFFFF
        return self._transaction_id

    def _build_request(self, fc: int, address: int, count: int) -> bytes:
        tid = self._next_tid()
        pdu = struct.pack(">BHH", fc, address, count)
        mbap = struct.pack(">HHHB", tid, 0, len(pdu) + 1, self.unit_id)
        return mbap + pdu

    def _send_recv(self, request: bytes) -> bytes:
        self._sock.sendall(request)
        # 先读 MBAP 头 (7 bytes)
        header = b""
        while len(header) < 7:
            chunk = self._sock.recv(7 - len(header))
            if not chunk:
                raise ConnectionError("连接已断开")
            header += chunk
        length = struct.unpack(">H", header[4:6])[0]
        body = b""
        while len(body) < length - 1:
            chunk = self._sock.recv(length - 1 - len(body))
            if not chunk:
                raise ConnectionError("连接已断开")
            body += chunk
        return body

    def _raw_read(self, fc: int, address: int, count: int, bool_mode: bool):
        try:
            req = self._build_request(fc, address, count)
            body = self._send_recv(req)
            resp_fc = body[0]
            if resp_fc & 0x80:
                code = body[1]
                raise ModbusError(f"Modbus 异常: {_MB_EXCEPTIONS.get(code, '未知')}")
            byte_count = body[1]
            data = body[2:]
            if bool_mode:
                result = []
                for byte in data:
                    for bit_pos in range(8):
                        if len(result) >= count:
                            break
                        result.append(bool(byte & (1 << bit_pos)))
                return result
            else:
                num = byte_count // 2
                return list(struct.unpack(f">{num}H", data[:byte_count]))
        except Exception as exc:
            logger.error(f"[ModbusTCP] socket 读取失败: {exc}")
            self._connected = False
            return []

    def _write_single(self, fc: int, address: int, value: int) -> bool:
        with self._lock:
            if not self._ensure_connected():
                return False
            if self._backend == "pymodbus":
                try:
                    fn = (self._pm_client.write_coil if fc == 0x05
                          else self._pm_client.write_register)
                    resp = fn(address, value, slave=self.unit_id)
                    return not resp.isError()
                except Exception as exc:
                    logger.error(f"[ModbusTCP] pymodbus 单写失败: {exc}")
                    return False
            # socket 后端
            try:
                tid = self._next_tid()
                pdu = struct.pack(">BHH", fc, address, value)
                mbap = struct.pack(">HHHB", tid, 0, len(pdu) + 1, self.unit_id)
                self._send_recv(mbap + pdu)
                return True
            except Exception as exc:
                logger.error(f"[ModbusTCP] socket 单写失败: {exc}")
                self._connected = False
                return False

    def _raw_write_multi(self, address: int, values: List[int]) -> bool:
        with self._lock:
            if not self._ensure_connected():
                return False
            try:
                count = len(values)
                byte_count = count * 2
                tid = self._next_tid()
                data = struct.pack(f">{count}H", *values)
                pdu = struct.pack(">BHHB", 0x10, address, count, byte_count) + data
                mbap = struct.pack(">HHHB", tid, 0, len(pdu) + 1, self.unit_id)
                self._send_recv(mbap + pdu)
                return True
            except Exception as exc:
                logger.error(f"[ModbusTCP] socket 多写失败: {exc}")
                self._connected = False
                return False

    def _raw_write_multi_coils(self, address: int, values: List[bool]) -> bool:
        with self._lock:
            if not self._ensure_connected():
                return False
            try:
                bool_values = [bool(value) for value in values]
                count = len(bool_values)
                byte_count = (count + 7) // 8
                encoded = bytearray(byte_count)
                for index, value in enumerate(bool_values):
                    if value:
                        encoded[index // 8] |= 1 << (index % 8)
                tid = self._next_tid()
                pdu = struct.pack(">BHHB", 0x0F, address, count, byte_count) + bytes(encoded)
                mbap = struct.pack(">HHHB", tid, 0, len(pdu) + 1, self.unit_id)
                self._send_recv(mbap + pdu)
                return True
            except Exception as exc:
                logger.error(f"[ModbusTCP] socket 多线圈写入失败: {exc}")
                self._connected = False
                return False

    def _notify(self, msg: str) -> None:
        logger.info(f"[ModbusTCP] {msg}")
        if self._on_status:
            try:
                self._on_status(msg)
            except Exception as exc:
                logger.exception("Modbus status callback failed: %s", exc)

    def get_status_info(self) -> dict:
        return {
            "host": self.host,
            "port": self.port,
            "unit_id": self.unit_id,
            "connected": self._connected,
            "backend": self._backend,
        }

    # ── 异步支持 ──────────────────────────────────────────────────────────

    def _write_loop(self) -> None:
        logger.info("[ModbusTCP] 后台异步写入 Worker 线程已启动")
        import queue
        while not self._stop_write.is_set():
            try:
                # 优先排空掉线缓冲区
                if self._connected:
                    with self._lock:
                        buffer_tasks = self._offline_buffer.read_all()
                        self._offline_buffer.clear()
                    
                    if buffer_tasks:
                        logger.info(f"[ModbusTCP] 重新连接成功，开始补发掉线缓冲区内 {len(buffer_tasks)} 个写任务...")
                        for t in buffer_tasks:
                            if self._stop_write.is_set():
                                break
                            t_type = t.get("type")
                            if t_type == "single_coil":
                                self._write_single(0x05, t["address"], 0xFF00 if t["value"] else 0x0000)
                            elif t_type == "single_register":
                                self._write_single(0x06, t["address"], t["value"] & 0xFFFF)
                            elif t_type == "multi_registers":
                                if self._backend == "pymodbus" and self._pm_client:
                                    self._pm_write_multi(t["address"], t["values"])
                                else:
                                    self._raw_write_multi(t["address"], t["values"])
                              # 补发机制流控，保护 PLC 网络（不足三）
                            elif t_type == "multi_coils":
                                if self._backend == "pymodbus" and self._pm_client:
                                    self._pm_write_multi_coils(t["address"], t["values"])
                                else:
                                    self._raw_write_multi_coils(t["address"], t["values"])
                            # 补发机制流控，保护 PLC 网络（不足三）
                            time.sleep(self.retry_delay_sec)

                try:
                    task = self._task_queue.get(timeout=self.queue_timeout_sec)
                except queue.Empty:
                    continue

                if task is None:
                    break

                # 掉线状态下，由后台工作线程写入磁盘持久化缓冲区，避免阻塞主推理进程（缺陷一）
                if not self._connected:
                    with self._lock:
                        self._offline_buffer.append(task)
                    logger.debug("[ModbusTCP] 后台线程暂存掉线任务至持久化缓存")
                    self._task_queue.task_done()
                    continue

                t_type = task.get("type")
                success = False
                if t_type == "single_coil":
                    success = self._write_single(0x05, task["address"], 0xFF00 if task["value"] else 0x0000)
                elif t_type == "single_register":
                    success = self._write_single(0x06, task["address"], task["value"] & 0xFFFF)
                elif t_type == "multi_registers":
                    if self._backend == "pymodbus" and self._pm_client:
                        success = self._pm_write_multi(task["address"], task["values"])
                      # 补发机制流控，保护 PLC 网络（不足三）
                    else:
                        success = self._raw_write_multi(task["address"], task["values"])
                elif t_type == "multi_coils":
                    if self._backend == "pymodbus" and self._pm_client:
                        success = self._pm_write_multi_coils(task["address"], task["values"])
                    else:
                        success = self._raw_write_multi_coils(task["address"], task["values"])

                if not success:
                    with self._lock:
                        self._offline_buffer.append(task)
                    logger.warning("[ModbusTCP] 后台写入失败，暂存至持久化缓存")

                self._task_queue.task_done()
            except Exception as exc:
                logger.error(f"[ModbusTCP] 异步写入 Worker 发生异常: {exc}")
        logger.info("[ModbusTCP] 后台异步写入 Worker 线程已退出")

    def _reconnect_loop(self) -> None:
        logger.info("[ModbusTCP] 自动重连循环已启动")
        base_sec = max(2.0, self.reconnect_base_sec)
        max_sec  = max(base_sec, self.reconnect_max_sec)
        exp_base = self.reconnect_exp_base
        jitter_ratio = self.reconnect_jitter_ratio
        check_interval = self.reconnect_check_interval_sec

        while not self._stop_reconnect.is_set():
            with self._lock:
                connected = self._connected
                attempts = self._reconnect_attempts

            if not connected:
                import random
                wait = min(base_sec * (exp_base ** attempts), max_sec)
                jitter = wait * random.uniform(0.0, jitter_ratio)  # noqa: S311 - retry jitter
                wait_sec = round(wait + jitter, 1)

                logger.info(f"[ModbusTCP] 检测到连接断开，将在 {wait_sec}s 后进行第 {attempts + 1} 次重连...")
                event_bus.publish("SYSTEM_OP", {
                    "action": "MODBUS_RECONNECT_ATTEMPT",
                    "status": "reconnecting",
                    "message": f"Modbus Gateway: Attempting reconnect {attempts + 1} in {wait_sec}s.",
                    "params": {"attempt": attempts + 1, "wait_sec": wait_sec, "host": self.host}
                }, sender="ModbusGateway")
                
                deadline = time.monotonic() + wait_sec
                while time.monotonic() < deadline and not self._stop_reconnect.is_set():
                    time.sleep(0.5)

                if self._stop_reconnect.is_set():
                    break

                logger.info("[ModbusTCP] 开始尝试重新连接 Modbus...")
                with self._lock:
                    self._reconnect_attempts += 1
                self.connect()
            else:
                time.sleep(check_interval)
        logger.info("[ModbusTCP] 自动重连循环已退出")


__all__ = ["ModbusTCPClient", "ModbusError"]
