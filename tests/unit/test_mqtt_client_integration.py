from __future__ import annotations

import importlib.metadata
import json
import socket
import threading
import time
from dataclasses import dataclass, field

from packaging.version import Version

from yolov8.core.protocols.mqtt_client import MQTTClient, MQTTConfig


def _encode_remaining_length(length: int) -> bytes:
    encoded = bytearray()
    while True:
        digit = length % 128
        length //= 128
        if length:
            digit |= 0x80
        encoded.append(digit)
        if not length:
            return bytes(encoded)


def _packet(packet_type_and_flags: int, payload: bytes) -> bytes:
    return (
        bytes([packet_type_and_flags])
        + _encode_remaining_length(len(payload))
        + payload
    )


def _recv_exact(connection: socket.socket, size: int) -> bytes:
    data = bytearray()
    while len(data) < size:
        chunk = connection.recv(size - len(data))
        if not chunk:
            raise EOFError("MQTT peer closed the connection")
        data.extend(chunk)
    return bytes(data)


def _recv_packet(connection: socket.socket) -> tuple[int, bytes]:
    first_byte = _recv_exact(connection, 1)[0]
    multiplier = 1
    remaining_length = 0
    while True:
        digit = _recv_exact(connection, 1)[0]
        remaining_length += (digit & 0x7F) * multiplier
        if not digit & 0x80:
            break
        multiplier *= 128
        if multiplier > 128**3:
            raise ValueError("invalid MQTT remaining length")
    return first_byte, _recv_exact(connection, remaining_length)


@dataclass
class MiniMQTTBroker:
    listener: socket.socket = field(init=False)
    port: int = field(init=False)
    thread: threading.Thread = field(init=False)
    connected: threading.Event = field(default_factory=threading.Event)
    subscribed: threading.Event = field(default_factory=threading.Event)
    published: threading.Event = field(default_factory=threading.Event)
    unsubscribed: threading.Event = field(default_factory=threading.Event)
    disconnected: threading.Event = field(default_factory=threading.Event)
    published_messages: list[tuple[str, bytes, int]] = field(default_factory=list)
    errors: list[Exception] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(1)
        self.listener.settimeout(5)
        self.port = self.listener.getsockname()[1]
        self.thread = threading.Thread(
            target=self._serve,
            name="MiniMQTTBroker",
            daemon=True,
        )

    def start(self) -> None:
        self.thread.start()

    def close(self) -> None:
        try:
            self.listener.close()
        except OSError:
            pass
        self.thread.join(5)

    def _serve(self) -> None:
        connection = None
        try:
            connection, _address = self.listener.accept()
            connection.settimeout(5)
            while True:
                first_byte, body = _recv_packet(connection)
                packet_type = first_byte >> 4
                if packet_type == 1:
                    self.connected.set()
                    connection.sendall(b"\x20\x02\x00\x00")
                elif packet_type == 3:
                    self._handle_publish(connection, first_byte, body)
                elif packet_type == 8:
                    self._handle_subscribe(connection, body)
                elif packet_type == 10:
                    packet_id = body[:2]
                    connection.sendall(b"\xb0\x02" + packet_id)
                    self.unsubscribed.set()
                elif packet_type == 12:
                    connection.sendall(b"\xd0\x00")
                elif packet_type == 14:
                    self.disconnected.set()
                    break
                else:
                    raise AssertionError(f"unexpected MQTT packet type {packet_type}")
        except Exception as exc:
            if not self.disconnected.is_set():
                self.errors.append(exc)
        finally:
            if connection is not None:
                connection.close()

    def _handle_publish(
        self,
        connection: socket.socket,
        first_byte: int,
        body: bytes,
    ) -> None:
        topic_length = int.from_bytes(body[:2], "big")
        topic_end = 2 + topic_length
        topic = body[2:topic_end].decode("utf-8")
        qos = (first_byte >> 1) & 0x03
        packet_id = body[topic_end : topic_end + 2] if qos else b""
        payload_start = topic_end + (2 if qos else 0)
        self.published_messages.append((topic, body[payload_start:], qos))
        if qos == 1:
            connection.sendall(b"\x40\x02" + packet_id)
        self.published.set()

    def _handle_subscribe(
        self,
        connection: socket.socket,
        body: bytes,
    ) -> None:
        packet_id = body[:2]
        topic_length = int.from_bytes(body[2:4], "big")
        requested_qos = body[4 + topic_length]
        connection.sendall(b"\x90\x03" + packet_id + bytes([requested_qos]))
        self.subscribed.set()

        topic = "factory/from-broker".encode()
        payload = json.dumps({"command": "start"}).encode()
        connection.sendall(
            _packet(0x30, len(topic).to_bytes(2, "big") + topic + payload)
        )


def test_real_paho_round_trip_against_local_mini_broker() -> None:
    assert Version(importlib.metadata.version("paho-mqtt")) >= Version("2.1")
    broker = MiniMQTTBroker()
    broker.start()
    messages: list[tuple[str, object]] = []
    message_received = threading.Event()
    client = MQTTClient(
        MQTTConfig(
            host="127.0.0.1",
            port=broker.port,
            client_id="mqtt-integration-test",
        ),
        config_manager={
            "mqtt": {
                "auto_reconnect": False,
                "connect_wait_sec": 2.0,
                "publish_ack_timeout_sec": 2.0,
                "disconnect_timeout_sec": 2.0,
            }
        },
    )
    client.on_message = lambda topic, payload: (
        messages.append((topic, payload)),
        message_received.set(),
    )

    try:
        assert client.connect()
        assert broker.connected.wait(2)
        assert client.subscribe("factory/#", qos=1)
        assert broker.subscribed.wait(2)
        assert message_received.wait(2)

        assert client.publish("factory/from-client", {"state": "ready"}, qos=1)
        assert broker.published.wait(2)
        assert client.unsubscribe("factory/#")
        assert broker.unsubscribed.wait(2)
    finally:
        client.disconnect()
        broker.close()

    assert broker.disconnected.is_set()
    assert broker.errors == []
    assert messages == [
        ("factory/from-broker", {"command": "start"}),
    ]
    assert broker.published_messages == [
        ("factory/from-client", b'{"state": "ready"}', 1),
    ]
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        mqtt_threads = [
            thread.name
            for thread in threading.enumerate()
            if thread.name.startswith(("MQTT", "paho-mqtt-client-"))
        ]
        if not mqtt_threads:
            break
        time.sleep(0.01)
    assert mqtt_threads == []
