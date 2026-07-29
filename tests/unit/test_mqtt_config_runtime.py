from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from yolov8.core.protocol_runtime_config import mqtt_defaults
from yolov8.core.protocols.mqtt_config import (
    MQTTConfig,
    MQTTMessage,
    MQTTRuntimeSettings,
    resolve_mqtt_config,
    serialize_payload,
    validate_qos,
    validate_topic,
)


class DictConfig:
    def __init__(self, values: dict):
        self._values = values

    def get(self, key: str, default=None):
        return self._values.get(key, default)


def test_mqtt_config_validates_tls_auth_and_last_will(tmp_path: Path) -> None:
    ca_file = tmp_path / "ca.pem"
    cert_file = tmp_path / "client.pem"
    key_file = tmp_path / "client.key"
    for path in (ca_file, cert_file, key_file):
        path.write_text("fixture", encoding="utf-8")

    config = MQTTConfig(
        host=" broker.local ",
        port="8883",
        client_id="node-1",
        keepalive="30",
        username="operator",
        password="secret",
        use_tls="true",
        qos_default="2",
        clean_session="false",
        tls_ca_file=str(ca_file),
        tls_cert_file=str(cert_file),
        tls_key_file=str(key_file),
        tls_insecure="0",
        will_topic="nodes/node-1/status",
        will_payload={"online": False},
        will_qos="1",
        will_retain=1,
    ).validated()

    assert config.host == "broker.local"
    assert config.port == 8883
    assert config.keepalive == 30
    assert config.qos_default == 2
    assert config.use_tls is True
    assert config.clean_session is False
    assert config.will_qos == 1
    assert config.will_retain is True


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"host": ""}, "host"),
        ({"port": 0}, "port"),
        ({"port": 65536}, "port"),
        ({"client_id": ""}, "client_id"),
        ({"client_id": "bad\x00id"}, "client_id"),
        ({"keepalive": -1}, "keepalive"),
        ({"qos_default": 3}, "qos_default"),
        ({"password": "secret"}, "username"),
        ({"use_tls": False, "tls_insecure": True}, "use_tls"),
        ({"tls_cert_file": __file__, "use_tls": True}, "同时配置"),
        ({"tls_ca_file": "missing-ca.pem", "use_tls": True}, "不存在"),
        ({"will_payload": {"offline": True}}, "will_topic"),
        ({"will_topic": "bad/#"}, "发布主题"),
    ],
)
def test_mqtt_config_rejects_invalid_connection_values(
    overrides: dict,
    message: str,
) -> None:
    values = {"host": "localhost", "port": 1883, **overrides}
    with pytest.raises((TypeError, ValueError), match=message):
        MQTTConfig(**values).validated()


@pytest.mark.parametrize(
    "topic",
    ["", "bad\x00topic", "factory/#/line", "factory/line+", "factory/#/tail"],
)
def test_mqtt_subscription_topic_validation_rejects_invalid_filters(
    topic: str,
) -> None:
    with pytest.raises(ValueError):
        validate_topic(topic, subscription=True)


@pytest.mark.parametrize("topic", ["factory/line", "factory/+/state", "factory/#"])
def test_mqtt_subscription_topic_validation_accepts_valid_filters(
    topic: str,
) -> None:
    assert validate_topic(topic, subscription=True) == topic


@pytest.mark.parametrize("topic", ["factory/#", "factory/+"])
def test_mqtt_publish_topic_rejects_wildcards(topic: str) -> None:
    with pytest.raises(ValueError, match="发布主题"):
        validate_topic(topic, subscription=False)


def test_mqtt_message_and_payload_serialization() -> None:
    message = MQTTMessage("factory/line", {"状态": "正常"}, qos="1", retain="yes")

    validated = message.validated()

    assert validated.qos == 1
    assert validated.retain is True
    assert serialize_payload(validated.payload).decode("utf-8") == '{"状态": "正常"}'
    assert serialize_payload("text") == b"text"
    assert serialize_payload(b"bytes") == b"bytes"
    with pytest.raises(TypeError):
        serialize_payload(["unsupported"])
    with pytest.raises(ValueError):
        serialize_payload({"bad": {1, 2}})


@pytest.mark.parametrize("value", [-1, 3, 1.5, True, "invalid"])
def test_validate_qos_rejects_invalid_values(value) -> None:
    with pytest.raises(ValueError):
        validate_qos(value)


def test_runtime_settings_load_and_normalize_nested_config() -> None:
    settings = MQTTRuntimeSettings.from_config(
        {
            "mqtt": {
                "offline_buffer_max_size": "4",
                "offline_buffer_overflow_policy": "DROP_OLDEST",
                "auto_reconnect": "false",
                "reconnect_sec": "0",
                "reconnect_max_sec": "2",
                "reconnect_exp_base": "1.5",
                "reconnect_jitter_ratio": "0.5",
                "reconnect_check_interval_sec": "0.01",
                "connect_wait_sec": "0.02",
                "publish_ack_timeout_sec": "0.03",
                "disconnect_timeout_sec": "0.04",
                "callback_queue_size": "7",
            }
        }
    )

    assert settings.offline_buffer_max_size == 4
    assert settings.offline_buffer_overflow_policy == "drop_oldest"
    assert settings.auto_reconnect is False
    assert settings.reconnect_base_sec == 0.0
    assert settings.callback_queue_size == 7


@pytest.mark.parametrize(
    "overrides",
    [
        {"offline_buffer_max_size": -1},
        {"offline_buffer_overflow_policy": "unknown"},
        {"auto_reconnect": "unknown"},
        {"reconnect_base_sec": -1},
        {"reconnect_base_sec": 2, "reconnect_max_sec": 1},
        {"reconnect_exp_base": 0.9},
        {"reconnect_jitter_ratio": 1.1},
        {"connect_wait_sec": 0},
        {"publish_ack_timeout_sec": float("nan")},
        {"disconnect_timeout_sec": 0},
        {"callback_queue_size": 0},
    ],
)
def test_runtime_settings_reject_invalid_values(overrides: dict) -> None:
    with pytest.raises(ValueError):
        MQTTRuntimeSettings(**overrides)


@pytest.mark.parametrize(
    "overrides",
    [
        {"connect_wait_sec": True},
        {"reconnect_base_sec": "not-a-number"},
    ],
)
def test_runtime_settings_reject_non_numeric_values(overrides: dict) -> None:
    with pytest.raises(ValueError):
        MQTTRuntimeSettings(**overrides)


def test_mqtt_defaults_and_resolution_include_connection_security_options() -> None:
    source = DictConfig(
        {
            "gui.protocol_hub.mqtt_host": "broker.local",
            "gui.protocol_hub.mqtt_port": "8883",
            "gui.protocol_hub.mqtt_client_id": "node-a",
            "gui.protocol_hub.mqtt_qos": "1",
            "mqtt.username": "operator",
            "mqtt.password": "secret",
            "mqtt.use_tls": "true",
            "mqtt.keepalive": "45",
            "mqtt.clean_session": "false",
            "mqtt.tls_insecure": "true",
            "mqtt.will_topic": "nodes/a/status",
            "mqtt.will_payload": "offline",
            "mqtt.will_qos": "2",
            "mqtt.will_retain": "yes",
        }
    )

    defaults = mqtt_defaults(source)
    resolved = resolve_mqtt_config(None, source).validated()

    assert defaults["use_tls"] is True
    assert defaults["clean_session"] is False
    assert resolved.host == "broker.local"
    assert resolved.port == 8883
    assert resolved.username == "operator"
    assert resolved.password == "secret"
    assert resolved.keepalive == 45
    assert resolved.will_topic == "nodes/a/status"
    assert resolved.will_qos == 2


def test_resolve_mqtt_config_preserves_explicit_values_and_fills_identity() -> None:
    source = DictConfig(
        {
            "gui.protocol_hub.mqtt_host": "default.local",
            "gui.protocol_hub.mqtt_port": 1883,
            "gui.protocol_hub.mqtt_qos": 2,
        }
    )
    provided = MQTTConfig(
        host="",
        port=0,
        client_id="explicit",
        qos_default=None,
    )

    resolved = resolve_mqtt_config(provided, source)

    assert resolved is not provided
    assert resolved.host == "default.local"
    assert resolved.port == 1883
    assert resolved.client_id == "explicit"
    assert resolved.qos_default == 2

    explicit = resolve_mqtt_config(
        MQTTConfig(
            host="explicit.local",
            port=2883,
            client_id="explicit",
            qos_default=0,
        ),
        source,
    )
    assert explicit.host == "explicit.local"
    assert explicit.port == 2883
    assert explicit.qos_default == 0


def test_mqtt_config_sections_and_dependency_contract_are_synchronized() -> None:
    root = Path(__file__).resolve().parents[2]
    config_paths = [
        root / "config.yaml",
        root / "yolov8" / "config" / "default_config.yaml",
        root / "yolov8" / "config.yaml",
    ]
    sections = [
        yaml.safe_load(path.read_text(encoding="utf-8"))["mqtt"]
        for path in config_paths
    ]

    assert sections[0] == sections[1] == sections[2]
    assert sections[0]["callback_queue_size"] > 0
    for requirement in (
        root / "requirements.txt",
        root / "requirements-gui.txt",
        root / "yolov8" / "requirements.txt",
        root / "yolov8" / "deployment" / "package" / "requirements.txt",
    ):
        assert "paho-mqtt>=2.1,<3.0" in requirement.read_text(encoding="utf-8")
