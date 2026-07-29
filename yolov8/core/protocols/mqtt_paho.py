"""Small paho-mqtt adapter helpers."""

from __future__ import annotations

import logging
from typing import Any

from yolov8.core.protocols.mqtt_config import MQTTConfig, serialize_payload

logger = logging.getLogger(__name__)


class MQTTDependencyError(RuntimeError):
    """Raised when the required paho-mqtt runtime is unavailable."""


def load_paho_module() -> Any:
    try:
        import paho.mqtt.client as mqtt
    except ImportError as exc:
        raise MQTTDependencyError(
            "MQTT 功能需要 paho-mqtt>=2.1,<3；请在当前环境中安装该依赖"
        ) from exc
    if not hasattr(mqtt, "CallbackAPIVersion"):
        raise MQTTDependencyError("paho-mqtt 版本过旧，需要 paho-mqtt>=2.1,<3")
    return mqtt


def reason_code_value(reason_code: Any) -> int:
    value = getattr(reason_code, "value", reason_code)
    try:
        return int(value)
    except (TypeError, ValueError):
        return -1


def configure_paho_client(client: Any, config: MQTTConfig) -> None:
    if config.username:
        client.username_pw_set(config.username, config.password or None)
    if config.use_tls:
        client.tls_set(
            ca_certs=config.tls_ca_file or None,
            certfile=config.tls_cert_file or None,
            keyfile=config.tls_key_file or None,
        )
        client.tls_insecure_set(config.tls_insecure)
    if config.will_topic:
        client.will_set(
            config.will_topic,
            payload=serialize_payload(config.will_payload),
            qos=config.will_qos,
            retain=config.will_retain,
        )


def shutdown_paho(client: Any) -> None:
    if client is None:
        return
    try:
        client.disconnect()
    except Exception as exc:
        logger.warning("Failed to disconnect paho MQTT client: %s", exc)
    try:
        client.loop_stop()
    except Exception as exc:
        logger.warning("Failed to stop paho MQTT loop: %s", exc)


def mqtt_success_code(module: Any = None) -> int:
    if module is None:
        try:
            module = load_paho_module()
        except MQTTDependencyError:
            return 0
    return int(getattr(module, "MQTT_ERR_SUCCESS", 0))


def result_code(result: Any) -> int:
    if isinstance(result, tuple):
        result = result[0]
    value = getattr(result, "rc", result)
    try:
        return int(value)
    except (TypeError, ValueError):
        return -1


__all__ = [
    "MQTTDependencyError",
    "configure_paho_client",
    "load_paho_module",
    "mqtt_success_code",
    "reason_code_value",
    "result_code",
    "shutdown_paho",
]
