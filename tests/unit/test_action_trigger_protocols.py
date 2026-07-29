from __future__ import annotations

import json

from yolov8.core.action_trigger import ActionTrigger, ModbusAction, MQTTAction
from yolov8.core.protocols.modbus_client import ModbusTCPClient


class DictConfig:
    def __init__(self, values: dict):
        self._values = values

    def get(self, key: str, default=None):
        return self._values.get(key, default)


def test_action_trigger_modbus_uses_config_defaults_and_bool_return(monkeypatch) -> None:
    instances = []

    class FakeModbusClient:
        def __init__(self, host: str, port: int):
            self.host = host
            self.port = port
            self.is_connected = False
            self.calls = []
            instances.append(self)

        def connect(self) -> bool:
            self.is_connected = True
            return True

        def write_multiple_coils(self, address: int, values: list[bool]) -> bool:
            self.calls.append(("coils", address, values))
            return True

    monkeypatch.setattr(
        "yolov8.core.protocols.modbus_client.ModbusTCPClient",
        FakeModbusClient,
    )
    trigger = ActionTrigger(
        DictConfig(
            {
                "gui.protocol_hub.modbus_host": "10.0.0.8",
                "gui.protocol_hub.modbus_port": 1502,
            }
        )
    )

    ok = trigger.dispatch_modbus(
        ModbusAction(function_code=15, address=7, value=[True, False, True])
    )

    assert ok is True
    assert instances[0].host == "10.0.0.8"
    assert instances[0].port == 1502
    assert instances[0].calls == [("coils", 7, [True, False, True])]


def test_action_trigger_mqtt_uses_config_defaults_and_current_client_api(monkeypatch) -> None:
    instances = []

    class FakeMQTTClient:
        def __init__(self, cfg):
            self.cfg = cfg
            self.published = []
            self.disconnected = False
            instances.append(self)

        def connect(self) -> bool:
            return True

        def publish(self, topic: str, payload: str, qos: int = 0) -> bool:
            self.published.append((topic, payload, qos))
            return True

        def disconnect(self) -> None:
            self.disconnected = True

    monkeypatch.setattr(
        "yolov8.core.protocols.mqtt_client.MQTTClient",
        FakeMQTTClient,
    )
    trigger = ActionTrigger(
        DictConfig(
            {
                "gui.protocol_hub.mqtt_host": "broker.local",
                "gui.protocol_hub.mqtt_port": 1884,
                "gui.protocol_hub.mqtt_publish_topic": "factory/alerts",
                "gui.protocol_hub.mqtt_client_id": "node-a",
            }
        )
    )

    ok = trigger.dispatch_mqtt(MQTTAction(), {"rule_id": "r1"})

    assert ok is True
    assert instances[0].cfg.host == "broker.local"
    assert instances[0].cfg.port == 1884
    assert instances[0].cfg.client_id == "node-a"
    topic, payload, qos = instances[0].published[0]
    assert topic == "factory/alerts"
    assert qos == 0
    assert json.loads(payload) == {"rule_id": "r1"}
    assert instances[0].disconnected is True


def test_action_trigger_mqtt_publish_failure_evicts_and_closes_client(
    monkeypatch,
) -> None:
    instances = []

    class MQTTStub:
        def __init__(self, cfg):
            self.cfg = cfg
            self.is_connected = False
            self.disconnected = False
            instances.append(self)

        def connect(self) -> bool:
            self.is_connected = True
            return True

        def publish(self, *_args, **_kwargs) -> bool:
            return False

        def disconnect(self) -> None:
            self.disconnected = True
            self.is_connected = False

    monkeypatch.setattr(
        "yolov8.core.protocols.mqtt_client.MQTTClient",
        MQTTStub,
    )
    trigger = ActionTrigger(
        DictConfig(
            {
                "gui.protocol_hub.mqtt_host": "broker.local",
                "gui.protocol_hub.mqtt_port": 1883,
                "gui.protocol_hub.mqtt_publish_topic": "factory/alerts",
            }
        )
    )

    assert trigger.dispatch_mqtt(MQTTAction(payload="alert")) is False
    assert instances[0].disconnected is True
    assert trigger._mqtt_pool == {}


def test_action_trigger_mqtt_connect_failure_closes_client(monkeypatch) -> None:
    instances = []

    class MQTTStub:
        def __init__(self, _cfg):
            self.disconnected = False
            instances.append(self)

        def connect(self) -> bool:
            return False

        def disconnect(self) -> None:
            self.disconnected = True

    monkeypatch.setattr(
        "yolov8.core.protocols.mqtt_client.MQTTClient",
        MQTTStub,
    )
    trigger = ActionTrigger(
        DictConfig(
            {
                "gui.protocol_hub.mqtt_host": "broker.local",
                "gui.protocol_hub.mqtt_port": 1883,
                "gui.protocol_hub.mqtt_publish_topic": "factory/alerts",
            }
        )
    )

    assert trigger.dispatch_mqtt(MQTTAction()) is False
    assert instances[0].disconnected is True


def test_modbus_raw_multiple_coils_encodes_fc15_frame() -> None:
    client = ModbusTCPClient(host="unused", port=1)
    sent: list[bytes] = []
    client._connected = True
    client._send_recv = lambda request: sent.append(request) or b""

    ok = client._raw_write_multi_coils(
        10,
        [True, False, True, True, False, False, False, True, True],
    )

    assert ok is True
    pdu = sent[0][7:]
    assert pdu[:6] == bytes([0x0F, 0x00, 0x0A, 0x00, 0x09, 0x02])
    assert pdu[6:] == bytes([0x8D, 0x01])
