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
from typing import Any, Callable, Dict, List, Optional, Union

from yolov8.core.protocol_runtime_config import modbus_defaults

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

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------

    def connect(self) -> bool:
        """建立连接，优先尝试 pymodbus，失败则降级为原生 socket。"""
        with self._lock:
            return self._connect_inner()

    def close(self) -> None:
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

    # ── 写操作 ────────────────────────────────────────────────────────────

    def write_single_coil(self, address: int, value: bool) -> bool:
        """FC05：写单个线圈。"""
        return self._write_single(0x05, address, 0xFF00 if value else 0x0000)

    def write_single_register(self, address: int, value: int) -> bool:
        """FC06：写单个保持寄存器。"""
        return self._write_single(0x06, address, value & 0xFFFF)

    def write_multiple_registers(self, address: int, values: List[int]) -> bool:
        """FC16：写多个保持寄存器。"""
        if self._backend == "pymodbus" and self._pm_client:
            return self._pm_write_multi(address, values)
        return self._raw_write_multi(address, values)

    def write_multiple_coils(self, address: int, values: List[bool]) -> bool:
        """FC15：写多个线圈。"""
        if self._backend == "pymodbus" and self._pm_client:
            return self._pm_write_multi_coils(address, values)
        return self._raw_write_multi_coils(address, values)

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
                timeout=self.timeout, retries=2,
            )
            ok = self._pm_client.connect()
            if ok:
                self._backend = "pymodbus"
                self._connected = True
                self._notify(f"✅ Modbus-TCP 已连接（pymodbus）→ {self.host}:{self.port}")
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
            return True
        except Exception as exc:
            self._connected = False
            self._notify(f"❌ Modbus-TCP 连接失败: {exc}")
            logger.error(f"[ModbusTCP] 连接失败: {exc}")
            return False

    def _close_inner(self) -> None:
        if self._pm_client:
            try:
                self._pm_client.close()
            except Exception:
                pass
            self._pm_client = None
        if self._sock:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None
        self._connected = False

    def _ensure_connected(self) -> bool:
        if self._connected:
            return True
        if self.auto_reconnect:
            return self._connect_inner()
        return False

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
            except Exception:
                pass

    def get_status_info(self) -> dict:
        return {
            "host": self.host,
            "port": self.port,
            "unit_id": self.unit_id,
            "connected": self._connected,
            "backend": self._backend,
        }


__all__ = ["ModbusTCPClient", "ModbusError"]
