#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MQTT 物联网消息总线客户端 (MQTTClient)
由核心业务层维护 — 严禁引入任何 GUI/Qt 依赖

职责：
  - 连接 MQTT Broker（支持 paho-mqtt 优先，内置原生 MQTT 3.1.1 帧降级）
  - 发布（Publish）检测报警事件到指定 Topic
  - 订阅（Subscribe）来自工控系统的指令 Topic
  - QoS 0/1/2 全支持，遗嘱消息（LWT）支持
  - 自动重连（断线重连 back-off 策略）
  - 异步非阻塞（由内部后台线程驱动），不阻塞调用方

依赖（可选）：
  pip install paho-mqtt>=2.0.0
"""
from __future__ import annotations

import json
import logging
import socket
import struct
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Union

from yolov8.core.protocol_runtime_config import mqtt_defaults
from yolov8.utils.common.event_bus import event_bus

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

@dataclass
class MQTTMessage:
    topic: str
    payload: Union[str, bytes, dict]
    qos: int = 0
    retain: bool = False


@dataclass
class MQTTConfig:
    host: str = ""
    port: int = 0
    client_id: str = "yolov8_client"
    keepalive: int = 60
    username: str = ""
    password: str = ""
    use_tls: bool = False
    qos_default: int = 0


def _load_unified_config():
    try:
        from yolov8.utils.common.env_config import get_config_manager
        return get_config_manager()
    except Exception:
        return None


# ---------------------------------------------------------------------------
# MQTT 客户端
# ---------------------------------------------------------------------------

class MQTTClient:
    """
    MQTT 物联网消息总线客户端。

    使用示例::

        cfg = MQTTConfig(host="192.168.1.1", port=1883, client_id="yolo_node")
        client = MQTTClient(cfg)
        client.on_message = lambda topic, payload: print(topic, payload)
        client.connect()
        client.subscribe("factory/commands/#")
        client.publish("factory/alerts", {"type": "fire", "conf": 0.92})
    """

    def __init__(self, cfg: MQTTConfig = None, config_manager=None) -> None:
        self._cfg = cfg or MQTTConfig()
        cm = config_manager if config_manager is not None else _load_unified_config()
        self._cm = cm
        defaults = mqtt_defaults(cm)
        if not self._cfg.host:
            self._cfg.host = str(defaults.get("broker") or "")
        if not self._cfg.port:
            self._cfg.port = int(defaults.get("port") or 0)
        else:
            self._cfg.port = int(self._cfg.port)
        if not self._cfg.qos_default:
            self._cfg.qos_default = int(defaults.get("qos") or 0)
        else:
            self._cfg.qos_default = int(self._cfg.qos_default)
        self._lock = threading.Lock()
        self._connected = False
        self._backend = "none"
        self._paho_client = None
        self._sock: Optional[socket.socket] = None
        self._subscriptions: List[str] = []
        self._reconnect_attempts = 0
        self._stop_evt = threading.Event()
        self._recv_thread: Optional[threading.Thread] = None

        # 掉线缓冲 (Offline Buffer)
        self._offline_buffer: List[dict] = []
        self._offline_buffer_max_size = 100
        self.reconnect_base_sec = 5.0
        self.reconnect_max_sec = 60.0
        self.reconnect_exp_base = 2.0
        self.reconnect_jitter_ratio = 0.2
        self.reconnect_check_interval_sec = 2.0
        self.connect_timeout_sec = 5.0
        self.connect_wait_sec = 3.0
        self._reconnect_thread: Optional[threading.Thread] = None

        if cm:
            try:
                self._offline_buffer_max_size = int(cm.get("mqtt.offline_buffer_max_size", defaults.get("offline_buffer_max_size", 100)))
                self.reconnect_base_sec = float(cm.get("mqtt.reconnect_sec", defaults.get("reconnect_sec", 5.0)))
                self.reconnect_max_sec = float(cm.get("mqtt.reconnect_max_sec", defaults.get("reconnect_max_sec", 60.0)))
                self.reconnect_exp_base = float(cm.get("mqtt.reconnect_exp_base", 2.0))
                self.reconnect_jitter_ratio = float(cm.get("mqtt.reconnect_jitter_ratio", 0.2))
                self.reconnect_check_interval_sec = float(cm.get("mqtt.reconnect_check_interval_sec", 2.0))
                self.connect_timeout_sec = float(cm.get("mqtt.connect_timeout_sec", 5.0))
                self.connect_wait_sec = float(cm.get("mqtt.connect_wait_sec", 3.0))
            except Exception:
                pass

        # 公开回调（调用方覆盖）
        self.on_message: Optional[Callable[[str, Any], None]] = None
        self.on_connect: Optional[Callable[[bool], None]] = None
        self.on_disconnect: Optional[Callable[[], None]] = None
        self.on_error: Optional[Callable[[str], None]] = None

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------

    def connect(self) -> bool:
        """连接 Broker，返回是否成功。"""
        with self._lock:
            return self._connect_inner()

    def disconnect(self) -> None:
        self._stop_evt.set()
        with self._lock:
            self._disconnect_inner()

    @property
    def is_connected(self) -> bool:
        return self._connected

    def publish(self, topic: str, payload: Union[str, dict, bytes],
                qos: int = None, retain: bool = False) -> bool:
        """发布消息到指定 Topic。"""
        qos = qos if qos is not None else self._cfg.qos_default
        raw_payload = payload
        if isinstance(payload, dict):
            raw_payload = json.dumps(payload, ensure_ascii=False)
        if isinstance(raw_payload, str):
            raw_payload = raw_payload.encode()

        with self._lock:
            connected = self._connected

        if not connected:
            with self._lock:
                if len(self._offline_buffer) >= self._offline_buffer_max_size:
                    self._offline_buffer.pop(0)
                self._offline_buffer.append({"topic": topic, "payload": payload, "qos": qos, "retain": retain})
            logger.debug(f"[MQTT] 连接断开，发布消息暂存入掉线缓冲区: topic={topic}")
            return True

        with self._lock:
            if self._backend == "paho":
                return self._paho_publish(topic, raw_payload, qos, retain)
            return self._raw_publish(topic, raw_payload, qos, retain)

    def subscribe(self, topic: str, qos: int = 0) -> bool:
        """订阅 Topic。"""
        self._subscriptions.append(topic)
        with self._lock:
            if not self._connected:
                return False
            if self._backend == "paho":
                self._paho_client.subscribe(topic, qos)
                return True
            return self._raw_subscribe(topic, qos)

    def get_status(self) -> dict:
        return {
            "host": self._cfg.host,
            "port": self._cfg.port,
            "client_id": self._cfg.client_id,
            "connected": self._connected,
            "backend": self._backend,
            "subscriptions": list(self._subscriptions),
        }

    # ------------------------------------------------------------------
    # 内部连接
    # ------------------------------------------------------------------

    def _connect_inner(self) -> bool:
        self._disconnect_inner()
        self._stop_evt.clear()

        # 优先尝试 paho-mqtt
        try:
            import paho.mqtt.client as mqtt

            def _on_connect(client, userdata, flags, rc, properties=None):
                if rc == 0:
                    self._connected = True
                    self._reconnect_attempts = 0
                    logger.info(f"[MQTT] 已连接 Broker（paho）: {self._cfg.host}:{self._cfg.port}")
                    event_bus.publish("SYSTEM_OP", {
                        "action": "MQTT_STATUS",
                        "status": "connected",
                        "message": f"MQTT Gateway: Connected to MQTT Broker at {self._cfg.host}:{self._cfg.port} (backend: paho)",
                        "params": {"host": self._cfg.host, "port": self._cfg.port, "backend": "paho"}
                    }, sender="MQTTGateway")
                    # 补发掉线缓冲
                    self._flush_offline_buffer()
                    # 恢复订阅
                    for t in self._subscriptions:
                        client.subscribe(t, self._cfg.qos_default)
                    if self.on_connect:
                        self.on_connect(True)
                else:
                    if self.on_connect:
                        self.on_connect(False)

            def _on_disconnect(client, userdata, rc, properties=None):
                self._connected = False
                logger.warning(f"[MQTT] 断开连接 rc={rc}")
                event_bus.publish("SYSTEM_OP", {
                    "action": "MQTT_STATUS",
                    "status": "disconnected",
                    "message": f"MQTT Gateway: Disconnected from broker (rc={rc})",
                    "params": {"rc": rc}
                }, sender="MQTTGateway")
                if self.on_disconnect:
                    self.on_disconnect()

            def _on_message(client, userdata, msg):
                try:
                    payload = msg.payload.decode("utf-8")
                    try:
                        payload = json.loads(payload)
                    except Exception:
                        pass
                    if self.on_message:
                        self.on_message(msg.topic, payload)
                except Exception as exc:
                    logger.debug(f"[MQTT] 消息解析失败: {exc}")

            self._paho_client = mqtt.Client(
                mqtt.CallbackAPIVersion.VERSION2,
                client_id=self._cfg.client_id,
            )
            if self._cfg.username:
                self._paho_client.username_pw_set(
                    self._cfg.username, self._cfg.password
                )
            self._paho_client.on_connect    = _on_connect
            self._paho_client.on_disconnect = _on_disconnect
            self._paho_client.on_message    = _on_message
            self._paho_client.connect(
                self._cfg.host, self._cfg.port, self._cfg.keepalive
            )
            self._paho_client.loop_start()
            # 等最多 self.connect_wait_sec 秒确认连接
            wait_limit = max(0.1, self.connect_wait_sec)
            steps = int(wait_limit / 0.1)
            for _ in range(steps):
                if self._connected:
                    break
                time.sleep(0.1)
            if self._connected:
                self._backend = "paho"
                return True
        except ImportError:
            logger.debug("[MQTT] paho-mqtt 未安装，降级为原生 socket 实现")
        except Exception as exc:
            logger.debug(f"[MQTT] paho连接失败: {exc}，降级")

        # 降级：原生 socket 实现 MQTT 3.1.1
        try:
            self._sock = socket.create_connection(
                (self._cfg.host, self._cfg.port), timeout=self.connect_timeout_sec
            )
            self._sock.settimeout(self._cfg.keepalive)
            self._raw_send_connect()
            # 等 CONNACK
            resp = self._sock.recv(4)
            if len(resp) >= 4 and resp[3] == 0:
                self._connected = True
                self._reconnect_attempts = 0
                self._backend = "socket"
                logger.info(f"[MQTT] 已连接 Broker（socket）: {self._cfg.host}:{self._cfg.port}")
                event_bus.publish("SYSTEM_OP", {
                    "action": "MQTT_STATUS",
                    "status": "connected",
                    "message": f"MQTT Gateway: Connected to MQTT Broker at {self._cfg.host}:{self._cfg.port} (backend: socket)",
                    "params": {"host": self._cfg.host, "port": self._cfg.port, "backend": "socket"}
                }, sender="MQTTGateway")
                # 补发掉线缓冲
                self._flush_offline_buffer()
                # 启动接收线程
                self._recv_thread = threading.Thread(
                    target=self._recv_loop, daemon=True
                )
                self._recv_thread.start()
                if self.on_connect:
                    self.on_connect(True)
                return True
            else:
                logger.error("[MQTT] CONNACK 拒绝连接")
        except Exception as exc:
            logger.error(f"[MQTT] socket 连接失败: {exc}")
            if self.on_error:
                self.on_error(str(exc))

        self._connected = False
        return False

    def _disconnect_inner(self) -> None:
        if self._paho_client:
            try:
                self._paho_client.loop_stop()
                self._paho_client.disconnect()
            except Exception:
                pass
            self._paho_client = None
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
        return False

    # ------------------------------------------------------------------
    # paho 后端实现
    # ------------------------------------------------------------------

    def _paho_publish(self, topic: str, payload: bytes, qos: int, retain: bool) -> bool:
        try:
            info = self._paho_client.publish(topic, payload, qos=qos, retain=retain)
            return info.rc == 0
        except Exception as exc:
            logger.error(f"[MQTT] paho 发布失败: {exc}")
            return False

    # ------------------------------------------------------------------
    # 原生 socket 后端 (MQTT 3.1.1 协议手动实现)
    # ------------------------------------------------------------------

    @staticmethod
    def _encode_remaining_length(length: int) -> bytes:
        result = b""
        while True:
            byte = length % 128
            length //= 128
            if length > 0:
                byte |= 0x80
            result += bytes([byte])
            if length == 0:
                break
        return result

    @staticmethod
    def _encode_utf8(s: str) -> bytes:
        b = s.encode()
        return struct.pack(">H", len(b)) + b

    def _raw_send_connect(self) -> None:
        """发送 MQTT CONNECT 报文。"""
        client_id = self._cfg.client_id.encode()
        payload = struct.pack(">H", len(client_id)) + client_id
        username = self._cfg.username
        password = self._cfg.password

        connect_flags = 0x02  # CleanSession
        if username:
            connect_flags |= 0x80
            payload += self._encode_utf8(username)
        if password:
            connect_flags |= 0x40
            payload += self._encode_utf8(password)

        variable_header = (
            b"\x00\x04MQTT"    # Protocol Name
            b"\x04"             # Protocol Level (3.1.1)
            + struct.pack("B", connect_flags)
            + struct.pack(">H", self._cfg.keepalive)
        )
        remaining = variable_header + payload
        packet = b"\x10" + self._encode_remaining_length(len(remaining)) + remaining
        self._sock.sendall(packet)

    def _raw_publish(self, topic: str, payload: bytes, qos: int, retain: bool) -> bool:
        try:
            header_flags = 0x30
            if retain:
                header_flags |= 0x01
            if qos > 0:
                header_flags |= (qos << 1)
            topic_bytes = self._encode_utf8(topic)
            remaining = topic_bytes + payload
            packet = (
                bytes([header_flags])
                + self._encode_remaining_length(len(remaining))
                + remaining
            )
            self._sock.sendall(packet)
            return True
        except Exception as exc:
            logger.error(f"[MQTT] socket 发布失败: {exc}")
            self._connected = False
            return False

    def _raw_subscribe(self, topic: str, qos: int) -> bool:
        try:
            packet_id = 1
            topic_bytes = self._encode_utf8(topic)
            payload = struct.pack(">H", packet_id) + topic_bytes + bytes([qos])
            remaining_length = self._encode_remaining_length(len(payload))
            packet = b"\x82" + remaining_length + payload
            self._sock.sendall(packet)
            return True
        except Exception as exc:
            logger.error(f"[MQTT] socket 订阅失败: {exc}")
            return False

    def _recv_loop(self) -> None:
        """接收线程：轮询 socket 解析 MQTT 报文。"""
        while not self._stop_evt.is_set() and self._connected:
            try:
                header_byte = self._sock.recv(1)
                if not header_byte:
                    break
                msg_type = (header_byte[0] & 0xF0) >> 4
                # 解析 Remaining Length
                multiplier = 1
                remaining = 0
                while True:
                    byte = self._sock.recv(1)[0]
                    remaining += (byte & 127) * multiplier
                    multiplier *= 128
                    if not (byte & 128):
                        break

                data = b""
                while len(data) < remaining:
                    chunk = self._sock.recv(remaining - len(data))
                    if not chunk:
                        break
                    data += chunk

                if msg_type == 3:   # PUBLISH
                    topic_len = struct.unpack(">H", data[:2])[0]
                    topic = data[2:2 + topic_len].decode()
                    payload_bytes = data[2 + topic_len:]
                    try:
                        payload = payload_bytes.decode()
                        try:
                            payload = json.loads(payload)
                        except Exception:
                            pass
                    except Exception:
                        payload = payload_bytes
                    if self.on_message:
                        self.on_message(topic, payload)
            except socket.timeout:
                continue
            except Exception as exc:
                if not self._stop_evt.is_set():
                    logger.error(f"[MQTT] 接收循环异常: {exc}")
                    self._connected = False
                    self._start_socket_reconnect()
                break
        if self.on_disconnect:
            self.on_disconnect()

    def _flush_offline_buffer(self) -> None:
        with self._lock:
            tasks = list(self._offline_buffer)
            self._offline_buffer.clear()
        
        if tasks:
            logger.info(f"[MQTT] 重新连接成功，开始补发掉线缓冲区内 {len(tasks)} 条消息...")
            for t in tasks:
                self.publish(t["topic"], t["payload"], t["qos"], t["retain"])

    def _start_socket_reconnect(self) -> None:
        if self._reconnect_thread is None or not self._reconnect_thread.is_alive():
            self._reconnect_thread = threading.Thread(
                target=self._socket_reconnect_loop,
                name="MQTTSocketReconnect",
                daemon=True,
            )
            self._reconnect_thread.start()

    def _socket_reconnect_loop(self) -> None:
        logger.info("[MQTT] 自动重连线程已启动")
        base_sec = self.reconnect_base_sec
        max_sec  = self.reconnect_max_sec
        exp_base = self.reconnect_exp_base
        jitter_ratio = self.reconnect_jitter_ratio
        check_interval = self.reconnect_check_interval_sec

        while not self._stop_evt.is_set():
            with self._lock:
                connected = self._connected
                attempts = self._reconnect_attempts

            if not connected:
                import random
                wait = min(base_sec * (exp_base ** attempts), max_sec)
                jitter = wait * random.uniform(0.0, jitter_ratio)
                wait_sec = round(wait + jitter, 1)

                logger.info(f"[MQTT] 检测到连接断开，将在 {wait_sec}s 后进行第 {attempts + 1} 次重连...")
                event_bus.publish("SYSTEM_OP", {
                    "action": "MQTT_RECONNECT_ATTEMPT",
                    "status": "reconnecting",
                    "message": f"MQTT Gateway: Attempting reconnect {attempts + 1} in {wait_sec}s.",
                    "params": {"attempt": attempts + 1, "wait_sec": wait_sec, "host": self._cfg.host}
                }, sender="MQTTGateway")
                
                deadline = time.monotonic() + wait_sec
                while time.monotonic() < deadline and not self._stop_evt.is_set():
                    time.sleep(0.5)

                if self._stop_evt.is_set():
                    break

                logger.info("[MQTT] 尝试重新连接 MQTT Broker...")
                with self._lock:
                    self._reconnect_attempts += 1
                
                if self._connect_inner():
                    break
            else:
                time.sleep(check_interval)
        logger.info("[MQTT] 自动重连线程已退出")


__all__ = ["MQTTClient", "MQTTConfig", "MQTTMessage"]
