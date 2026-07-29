"""Validated MQTT connection and runtime settings."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Optional, Union

from yolov8.core.protocol_runtime_config import cfg_get, mqtt_defaults

Payload = Union[str, bytes, dict]


def _strict_bool(value: Any, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
    if isinstance(value, int) and value in {0, 1}:
        return bool(value)
    raise ValueError(f"{field_name} 必须是布尔值")


def _integer(value: Any, field_name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} 必须是整数")
    try:
        converted = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} 必须是整数") from exc
    if isinstance(value, float) and not value.is_integer():
        raise ValueError(f"{field_name} 必须是整数")
    return converted


def _finite_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} 必须是有限数值")
    try:
        converted = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} 必须是有限数值") from exc
    if converted != converted or converted in {float("inf"), float("-inf")}:
        raise ValueError(f"{field_name} 必须是有限数值")
    return converted


def validate_qos(value: Any, field_name: str = "qos") -> int:
    qos = _integer(value, field_name)
    if qos not in {0, 1, 2}:
        raise ValueError(f"{field_name} 必须是 0、1 或 2")
    return qos


def validate_topic(topic: Any, *, subscription: bool) -> str:
    normalized = str(topic or "")
    encoded = normalized.encode("utf-8")
    label = "MQTT 订阅过滤器" if subscription else "MQTT 发布主题"
    if not encoded:
        raise ValueError(f"{label}不能为空")
    if len(encoded) > 65535 or "\x00" in normalized:
        raise ValueError(f"{label}不是有效的 MQTT UTF-8 字符串")
    if not subscription and ("#" in normalized or "+" in normalized):
        raise ValueError("MQTT 发布主题不能包含通配符 # 或 +")
    if subscription:
        levels = normalized.split("/")
        for index, level in enumerate(levels):
            if "#" in level and (level != "#" or index != len(levels) - 1):
                raise ValueError("MQTT # 通配符必须独占最后一个主题层级")
            if "+" in level and level != "+":
                raise ValueError("MQTT + 通配符必须独占一个主题层级")
    return normalized


def serialize_payload(payload: Payload) -> bytes:
    if isinstance(payload, bytes):
        return payload
    if isinstance(payload, str):
        return payload.encode("utf-8")
    if isinstance(payload, dict):
        try:
            return json.dumps(payload, ensure_ascii=False).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"MQTT 字典载荷无法序列化: {exc}") from exc
    raise TypeError("MQTT payload 仅支持 str、bytes 或 dict")


@dataclass
class MQTTMessage:
    topic: str
    payload: Payload
    qos: int = 0
    retain: bool = False

    def validated(self) -> "MQTTMessage":
        return replace(
            self,
            topic=validate_topic(self.topic, subscription=False),
            qos=validate_qos(self.qos),
            retain=_strict_bool(self.retain, "retain"),
        )


@dataclass
class MQTTConfig:
    host: str = ""
    port: int = 0
    client_id: str = "yolov8_client"
    keepalive: int = 60
    username: str = ""
    password: str = ""
    use_tls: bool = False
    qos_default: Optional[int] = None
    clean_session: bool = True
    tls_ca_file: str = ""
    tls_cert_file: str = ""
    tls_key_file: str = ""
    tls_insecure: bool = False
    will_topic: str = ""
    will_payload: Payload = ""
    will_qos: int = 0
    will_retain: bool = False

    def validated(self) -> "MQTTConfig":
        host = str(self.host or "").strip()
        if not host:
            raise ValueError("MQTT host 不能为空")
        port = _integer(self.port, "MQTT port")
        if not 1 <= port <= 65535:
            raise ValueError("MQTT port 必须位于 1..65535")

        client_id = str(self.client_id or "")
        client_id_bytes = client_id.encode("utf-8")
        if not client_id_bytes or len(client_id_bytes) > 65535 or "\x00" in client_id:
            raise ValueError("MQTT client_id 不是有效的 MQTT UTF-8 字符串")

        keepalive = _integer(self.keepalive, "MQTT keepalive")
        if not 0 <= keepalive <= 65535:
            raise ValueError("MQTT keepalive 必须位于 0..65535")
        qos_default = validate_qos(
            0 if self.qos_default is None else self.qos_default,
            "MQTT qos_default",
        )
        username = str(self.username or "")
        password = str(self.password or "")
        if password and not username:
            raise ValueError("MQTT password 不能在 username 为空时单独配置")

        use_tls = _strict_bool(self.use_tls, "MQTT use_tls")
        tls_insecure = _strict_bool(self.tls_insecure, "MQTT tls_insecure")
        tls_ca_file = self._validated_optional_file(self.tls_ca_file, "tls_ca_file")
        tls_cert_file = self._validated_optional_file(
            self.tls_cert_file,
            "tls_cert_file",
        )
        tls_key_file = self._validated_optional_file(self.tls_key_file, "tls_key_file")
        if bool(tls_cert_file) != bool(tls_key_file):
            raise ValueError("MQTT TLS 客户端证书与私钥必须同时配置")
        if (tls_ca_file or tls_cert_file or tls_insecure) and not use_tls:
            raise ValueError("MQTT TLS 证书参数要求 use_tls=true")

        will_topic = str(self.will_topic or "")
        will_qos = validate_qos(self.will_qos, "MQTT will_qos")
        will_retain = _strict_bool(self.will_retain, "MQTT will_retain")
        if will_topic:
            will_topic = validate_topic(will_topic, subscription=False)
            serialize_payload(self.will_payload)
        elif not (self.will_payload == "" or self.will_payload == b""):
            raise ValueError("MQTT will_payload 要求同时配置 will_topic")

        return replace(
            self,
            host=host,
            port=port,
            client_id=client_id,
            keepalive=keepalive,
            username=username,
            password=password,
            use_tls=use_tls,
            qos_default=qos_default,
            clean_session=_strict_bool(self.clean_session, "MQTT clean_session"),
            tls_ca_file=tls_ca_file,
            tls_cert_file=tls_cert_file,
            tls_key_file=tls_key_file,
            tls_insecure=tls_insecure,
            will_topic=will_topic,
            will_qos=will_qos,
            will_retain=will_retain,
        )

    @staticmethod
    def _validated_optional_file(value: Any, field_name: str) -> str:
        normalized = str(value or "").strip()
        if normalized and not Path(normalized).is_file():
            raise ValueError(f"MQTT {field_name} 文件不存在: {normalized}")
        return normalized


@dataclass(frozen=True)
class MQTTRuntimeSettings:
    offline_buffer_max_size: int = 100
    offline_buffer_overflow_policy: str = "reject_new"
    auto_reconnect: bool = True
    reconnect_base_sec: float = 5.0
    reconnect_max_sec: float = 60.0
    reconnect_exp_base: float = 2.0
    reconnect_jitter_ratio: float = 0.2
    reconnect_check_interval_sec: float = 2.0
    connect_wait_sec: float = 3.0
    publish_ack_timeout_sec: float = 5.0
    disconnect_timeout_sec: float = 5.0
    callback_queue_size: int = 1000

    def __post_init__(self) -> None:
        max_size = _integer(
            self.offline_buffer_max_size,
            "mqtt.offline_buffer_max_size",
        )
        if max_size < 0:
            raise ValueError("mqtt.offline_buffer_max_size 不能小于 0")
        object.__setattr__(self, "offline_buffer_max_size", max_size)
        callback_queue_size = _integer(
            self.callback_queue_size,
            "mqtt.callback_queue_size",
        )
        if callback_queue_size <= 0:
            raise ValueError("mqtt.callback_queue_size 必须大于 0")
        object.__setattr__(self, "callback_queue_size", callback_queue_size)

        policy = str(self.offline_buffer_overflow_policy or "").strip().lower()
        if policy not in {"reject_new", "drop_oldest"}:
            raise ValueError(
                "mqtt.offline_buffer_overflow_policy 必须是 reject_new 或 drop_oldest"
            )
        object.__setattr__(self, "offline_buffer_overflow_policy", policy)
        object.__setattr__(
            self,
            "auto_reconnect",
            _strict_bool(self.auto_reconnect, "mqtt.auto_reconnect"),
        )

        numeric_fields = {
            "reconnect_base_sec": self.reconnect_base_sec,
            "reconnect_max_sec": self.reconnect_max_sec,
            "reconnect_exp_base": self.reconnect_exp_base,
            "reconnect_jitter_ratio": self.reconnect_jitter_ratio,
            "reconnect_check_interval_sec": self.reconnect_check_interval_sec,
            "connect_wait_sec": self.connect_wait_sec,
            "publish_ack_timeout_sec": self.publish_ack_timeout_sec,
            "disconnect_timeout_sec": self.disconnect_timeout_sec,
        }
        converted = {
            name: _finite_float(value, f"mqtt.{name}")
            for name, value in numeric_fields.items()
        }
        if converted["reconnect_base_sec"] < 0:
            raise ValueError("mqtt.reconnect_base_sec 不能小于 0")
        if converted["reconnect_max_sec"] < converted["reconnect_base_sec"]:
            raise ValueError("mqtt.reconnect_max_sec 不能小于 reconnect_base_sec")
        if converted["reconnect_exp_base"] < 1:
            raise ValueError("mqtt.reconnect_exp_base 不能小于 1")
        if not 0 <= converted["reconnect_jitter_ratio"] <= 1:
            raise ValueError("mqtt.reconnect_jitter_ratio 必须位于 [0, 1]")
        for field_name in (
            "reconnect_check_interval_sec",
            "connect_wait_sec",
            "publish_ack_timeout_sec",
            "disconnect_timeout_sec",
        ):
            if converted[field_name] <= 0:
                raise ValueError(f"mqtt.{field_name} 必须大于 0")
        for name, value in converted.items():
            object.__setattr__(self, name, value)

    @classmethod
    def from_config(cls, config: Any = None) -> "MQTTRuntimeSettings":
        return cls(
            offline_buffer_max_size=cfg_get(
                config,
                "mqtt.offline_buffer_max_size",
                100,
            ),
            offline_buffer_overflow_policy=cfg_get(
                config,
                "mqtt.offline_buffer_overflow_policy",
                "reject_new",
            ),
            auto_reconnect=cfg_get(config, "mqtt.auto_reconnect", True),
            reconnect_base_sec=cfg_get(config, "mqtt.reconnect_sec", 5.0),
            reconnect_max_sec=cfg_get(config, "mqtt.reconnect_max_sec", 60.0),
            reconnect_exp_base=cfg_get(config, "mqtt.reconnect_exp_base", 2.0),
            reconnect_jitter_ratio=cfg_get(
                config,
                "mqtt.reconnect_jitter_ratio",
                0.2,
            ),
            reconnect_check_interval_sec=cfg_get(
                config,
                "mqtt.reconnect_check_interval_sec",
                2.0,
            ),
            connect_wait_sec=cfg_get(config, "mqtt.connect_wait_sec", 3.0),
            publish_ack_timeout_sec=cfg_get(
                config,
                "mqtt.publish_ack_timeout_sec",
                5.0,
            ),
            disconnect_timeout_sec=cfg_get(
                config,
                "mqtt.disconnect_timeout_sec",
                5.0,
            ),
            callback_queue_size=cfg_get(
                config,
                "mqtt.callback_queue_size",
                1000,
            ),
        )


def resolve_mqtt_config(
    provided: MQTTConfig | None,
    config_manager: Any,
) -> MQTTConfig:
    defaults: Mapping[str, Any] = mqtt_defaults(config_manager)
    if provided is None:
        config = MQTTConfig(
            host=str(defaults.get("broker") or ""),
            port=defaults.get("port") or 0,
            client_id=str(defaults.get("client_id") or "yolov8_client"),
            keepalive=defaults.get("keepalive") or 60,
            username=str(defaults.get("username") or ""),
            password=str(defaults.get("password") or ""),
            use_tls=defaults.get("use_tls", False),
            qos_default=defaults.get("qos", 0),
            clean_session=defaults.get("clean_session", True),
            tls_ca_file=str(defaults.get("tls_ca_file") or ""),
            tls_cert_file=str(defaults.get("tls_cert_file") or ""),
            tls_key_file=str(defaults.get("tls_key_file") or ""),
            tls_insecure=defaults.get("tls_insecure", False),
            will_topic=str(defaults.get("will_topic") or ""),
            will_payload=defaults.get("will_payload", ""),
            will_qos=defaults.get("will_qos", 0),
            will_retain=defaults.get("will_retain", False),
        )
    else:
        config = replace(provided)
        if not config.host:
            config.host = str(defaults.get("broker") or "")
        if not config.port:
            config.port = defaults.get("port") or 0
        if config.qos_default is None:
            config.qos_default = defaults.get("qos", 0)
    return config


__all__ = [
    "MQTTConfig",
    "MQTTMessage",
    "MQTTRuntimeSettings",
    "Payload",
    "resolve_mqtt_config",
    "serialize_payload",
    "validate_qos",
    "validate_topic",
]
