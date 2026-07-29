from __future__ import annotations

import pytest

from yolov8.core.twin_websocket_streamer import StreamerConfig
from yolov8.core.vlm_rule_engine import VLMRuleEngine
from yolov8.plugins.gesture_command_router import GestureCommandRouter
from yolov8.utils.api import web_mirror


class DictConfig:
    def __init__(self, values: dict):
        self.values = values

    def get(self, key: str, default=None, **_kwargs):
        return self.values.get(key, default)


def test_web_mirror_uses_configured_bind_host_and_port() -> None:
    cfg = DictConfig({"web_mirror.host": "127.0.0.2", "web_mirror.port": 5055})

    server = web_mirror.WebMirrorServer(cfg=cfg)

    assert server.host == "127.0.0.2"
    assert server.port == 5055


def test_twin_streamer_config_reads_unified_defaults() -> None:
    cfg = DictConfig(
        {
            "twin_streamer.host": "127.0.0.3",
            "twin_streamer.port": 9876,
            "twin_streamer.max_fps": 12.5,
            "twin_streamer.max_clients": 9,
            "twin_streamer.compress": True,
            "twin_streamer.shutdown_timeout_sec": 1.5,
        }
    )

    parsed = StreamerConfig.from_config(cfg)

    assert parsed.host == "127.0.0.3"
    assert parsed.port == 9876
    assert parsed.max_fps == 12.5
    assert parsed.max_clients == 9
    assert parsed.compress is True
    assert parsed.shutdown_timeout_sec == 1.5


def test_vlm_rule_engine_modbus_action_uses_protocol_hub_defaults(monkeypatch) -> None:
    from yolov8.core.protocols import modbus_client

    created = []

    class FakeModbusClient:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.writes = []
            created.append(self)

        def connect(self):
            return True

        def write_single_register(self, address, value):
            self.writes.append(("register", address, value))
            return True

        def close(self):
            self.closed = True

    monkeypatch.setattr(modbus_client, "ModbusTCPClient", FakeModbusClient)
    cfg = DictConfig(
        {
            "gui.protocol_hub.modbus_host": "10.0.0.10",
            "gui.protocol_hub.modbus_port": 1502,
            "gui.protocol_hub.modbus_unit_id": 7,
        }
    )

    VLMRuleEngine(cfg=cfg)._do_modbus({"address": 12, "value": 34})

    assert created[0].kwargs == {"host": "10.0.0.10", "port": 1502, "unit_id": 7}
    assert created[0].writes == [("register", 12, 34)]


def test_gesture_router_mqtt_action_uses_current_client_api_and_defaults(monkeypatch) -> None:
    from yolov8.core.protocols import mqtt_client

    created = []

    class FakeMQTTClient:
        def __init__(self, cfg):
            self.cfg = cfg
            self.published = []
            self.disconnected = False
            self.connected = False
            created.append(self)

        def connect(self):
            self.connected = True
            return True

        def publish(self, topic, payload, qos=0, retain=False):
            self.published.append((topic, payload, qos, retain))
            return True

        def disconnect(self):
            self.disconnected = True

    monkeypatch.setattr(mqtt_client, "MQTTClient", FakeMQTTClient)
    cfg = DictConfig(
        {
            "gui.protocol_hub.mqtt_host": "10.0.0.20",
            "gui.protocol_hub.mqtt_port": 2883,
            "gui.protocol_hub.mqtt_client_id": "gesture-test",
            "gui.protocol_hub.mqtt_publish_topic": "factory/default",
            "gui.protocol_hub.mqtt_qos": 1,
        }
    )

    GestureCommandRouter(cfg=cfg)._do_mqtt({"payload": "START"})

    assert created[0].cfg.host == "10.0.0.20"
    assert created[0].cfg.port == 2883
    assert created[0].cfg.client_id == "gesture-test"
    assert created[0].cfg.qos_default == 1
    assert created[0].connected is True
    assert created[0].published == [("factory/default", "START", 1, False)]
    assert created[0].disconnected is True


def test_gesture_router_mqtt_connect_failure_does_not_publish(monkeypatch) -> None:
    from yolov8.core.protocols import mqtt_client

    created = []

    class FakeMQTTClient:
        def __init__(self, cfg):
            self.cfg = cfg
            self.published = []
            self.disconnected = False
            created.append(self)

        def connect(self):
            return False

        def publish(self, *args, **kwargs):
            self.published.append((args, kwargs))
            return True

        def disconnect(self):
            self.disconnected = True

    monkeypatch.setattr(mqtt_client, "MQTTClient", FakeMQTTClient)
    router = GestureCommandRouter(
        cfg=DictConfig(
            {
                "gui.protocol_hub.mqtt_host": "broker.local",
                "gui.protocol_hub.mqtt_port": 1883,
                "gui.protocol_hub.mqtt_publish_topic": "factory/default",
            }
        )
    )

    with pytest.raises(RuntimeError, match="connect failed"):
        router._do_mqtt({"payload": "START"})
    assert created[0].published == []
    assert created[0].disconnected is True
