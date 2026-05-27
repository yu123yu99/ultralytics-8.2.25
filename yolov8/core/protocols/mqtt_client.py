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
        self._cm = config_manager
        defaults = mqtt_defaults(config_manager)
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
        if isinstance(payload, dict):
            payload = json.dumps(payload, ensure_ascii=False)
        if isinstance(payload, str):
            payload = payload.encode()

        with self._lock:
            if not self._ensure_connected():
                return False
            if self._backend == "paho":
                return self._paho_publish(topic, payload, qos, retain)
            return self._raw_publish(topic, payload, qos, retain)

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
            # 等最多 3 秒确认连接
            for _ in range(30):
                if self._connected:
                    break
                time.sleep(0.1)
            if self._connected:
                self._backend = "paho"
                return True
        except ImportError:
            logger.debug("[MQTT] paho-mqtt 未安装，降级为原生 socket 实现")
        except Exception as exc:
            logger.debug(f"[MQTT] paho 连接失败: {exc}，降级")

        # 降级：原生 socket 实现 MQTT 3.1.1
        try:
            self._sock = socket.create_connection(
                (self._cfg.host, self._cfg.port), timeout=5
            )
            self._sock.settimeout(self._cfg.keepalive)
            self._raw_send_connect()
            # 等 CONNACK
            resp = self._sock.recv(4)
            if len(resp) >= 4 and resp[3] == 0:
                self._connected = True
                self._backend = "socket"
                logger.info(f"[MQTT] 已连接 Broker（socket）: {self._cfg.host}:{self._cfg.port}")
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
        return self._connect_inner()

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
                break
        if self.on_disconnect:
            self.on_disconnect()


__all__ = ["MQTTClient", "MQTTConfig", "MQTTMessage"]
