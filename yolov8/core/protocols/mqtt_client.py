"""Reliable MQTT 3.1.1 client built on paho-mqtt 2.x.

The wrapper owns validation, reconnect policy, subscription restoration,
bounded offline buffering, callback isolation, TLS, and last-will setup.
It intentionally delegates MQTT framing and QoS state machines to paho.
"""

from __future__ import annotations

import logging
import random
import threading
import time
from typing import Any, Callable, Optional

from yolov8.core.protocols.mqtt_config import (
    MQTTConfig,
    MQTTMessage,
    MQTTRuntimeSettings,
    Payload,
    resolve_mqtt_config,
    serialize_payload,
    validate_qos,
    validate_topic,
)
from yolov8.core.protocols.mqtt_paho import (
    MQTTDependencyError,
    configure_paho_client,
    load_paho_module as _load_paho_module,
    mqtt_success_code,
    reason_code_value as _reason_code_value,
    result_code,
    shutdown_paho,
)
from yolov8.core.protocols.mqtt_runtime import (
    CallbackDispatcher,
    OfflineMessageBuffer,
)
from yolov8.core.protocols.mqtt_subscriptions import SubscriptionRegistry
from yolov8.utils.common.event_bus import event_bus

logger = logging.getLogger(__name__)


def _load_unified_config() -> Any:
    try:
        from yolov8.utils.common.env_config import get_config_manager

        return get_config_manager()
    except Exception as exc:
        logger.warning("MQTT unified configuration is unavailable: %s", exc)
        return None


class MQTTClient:
    """Thread-safe MQTT client with deterministic lifecycle semantics."""

    def __init__(
        self,
        cfg: MQTTConfig | None = None,
        config_manager: Any = None,
        *,
        paho_module: Any = None,
    ) -> None:
        manager = (
            config_manager if config_manager is not None else _load_unified_config()
        )
        self._cm = manager
        self._cfg = resolve_mqtt_config(cfg, manager)
        self._settings = MQTTRuntimeSettings.from_config(manager)
        self._paho_module = paho_module

        self._state_lock = threading.RLock()
        self._lifecycle_lock = threading.Lock()
        self._flush_lock = threading.Lock()
        self._connected = False
        self._backend = "none"
        self._paho_client: Any = None
        self._subscriptions = SubscriptionRegistry()
        self._connection_epoch = 0
        self._offline_buffer = OfflineMessageBuffer(
            self._settings.offline_buffer_max_size,
            self._settings.offline_buffer_overflow_policy,
        )
        self._reconnect_attempts = 0
        self._generation = 0
        self._connect_event = threading.Event()
        self._connect_result: Optional[bool] = None

        self._stop_evt = threading.Event()
        self._stop_evt.set()
        self._reconnect_thread: Optional[threading.Thread] = None
        self._post_connect_thread: Optional[threading.Thread] = None

        self._callback_dispatcher = CallbackDispatcher(
            queue_size=self._settings.callback_queue_size,
            poll_interval_sec=self._settings.reconnect_check_interval_sec,
            join_timeout_sec=self._settings.disconnect_timeout_sec,
        )

        self.on_message: Optional[Callable[[str, Any], None]] = None
        self.on_connect: Optional[Callable[[bool], None]] = None
        self.on_disconnect: Optional[Callable[[], None]] = None
        self.on_error: Optional[Callable[[str], None]] = None

    def connect(self) -> bool:
        """Connect synchronously up to the configured wait timeout."""
        retryable = False
        with self._lifecycle_lock:
            with self._state_lock:
                if self._connected:
                    return True
            self._stop_evt.clear()
            self._ensure_callback_worker()
            success, retryable = self._connect_once()

        if (
            not success
            and retryable
            and self._settings.auto_reconnect
            and not self._stop_evt.is_set()
        ):
            self._start_reconnect()
        elif not success:
            self._stop_callback_worker()
        return success

    def disconnect(self) -> None:
        """Stop reconnect work, close the paho loop, and join owned threads."""
        self._stop_evt.set()
        self._connect_event.set()
        with self._lifecycle_lock:
            with self._state_lock:
                was_connected = self._connected
                client = self._detach_client_locked()
                self._reconnect_attempts = 0
            self._shutdown_paho(client)

        self._join_thread(self._reconnect_thread)
        self._join_thread(self._post_connect_thread)
        with self._state_lock:
            self._reconnect_thread = None
            self._post_connect_thread = None
        if was_connected:
            self._emit_status_event("disconnected", "Client disconnected")
            self._dispatch_callback(self.on_disconnect)
        self._stop_callback_worker()

    def close(self) -> None:
        self.disconnect()

    def __enter__(self) -> "MQTTClient":
        return self

    def __exit__(self, _exc_type, _exc, _traceback) -> None:
        self.disconnect()

    @property
    def is_connected(self) -> bool:
        with self._state_lock:
            return self._connected

    def publish(
        self,
        topic: str,
        payload: Payload,
        qos: int | None = None,
        retain: bool = False,
    ) -> bool:
        """Publish now or accept into the bounded offline queue.

        ``True`` means the message was handed to paho, acknowledged for QoS
        1/2, or safely accepted into the offline queue.
        """
        try:
            message = MQTTMessage(
                topic=topic,
                payload=payload,
                qos=self._cfg.qos_default if qos is None else qos,
                retain=retain,
            ).validated()
            raw_payload = serialize_payload(message.payload)
        except (TypeError, ValueError) as exc:
            self._report_error(str(exc))
            return False

        with self._state_lock:
            connected = self._connected
            has_buffered_messages = bool(self._offline_buffer)
        if not connected:
            return self._enqueue_offline(message)
        if has_buffered_messages:
            accepted = self._enqueue_offline(message)
            if accepted:
                self._flush_offline_buffer()
            return accepted

        if self._publish_now(message, raw_payload):
            return True
        return self._enqueue_offline(message)

    def subscribe(self, topic: str, qos: int = 0) -> bool:
        """Register a subscription and apply it immediately when connected."""
        try:
            normalized_topic = validate_topic(topic, subscription=True)
            normalized_qos = validate_qos(qos)
        except ValueError as exc:
            self._report_error(str(exc))
            return False

        with self._state_lock:
            client = self._paho_client if self._connected else None
            epoch = self._connection_epoch
        return self._subscriptions.subscribe(
            normalized_topic,
            normalized_qos,
            client=client,
            connection_epoch=epoch,
            subscribe_call=self._paho_subscribe,
            is_current=self._is_subscription_connection_current,
        )

    def unsubscribe(self, topic: str) -> bool:
        """Remove a subscription locally and from the active broker session."""
        try:
            normalized_topic = validate_topic(topic, subscription=True)
        except ValueError as exc:
            self._report_error(str(exc))
            return False

        with self._state_lock:
            client = self._paho_client if self._connected else None
        return self._subscriptions.unsubscribe(
            normalized_topic,
            client=client,
            unsubscribe_call=self._paho_unsubscribe,
        )

    def get_status(self) -> dict[str, Any]:
        subscription_qos = self._subscriptions.snapshot()
        with self._state_lock:
            return {
                "host": self._cfg.host,
                "port": self._cfg.port,
                "client_id": self._cfg.client_id,
                "connected": self._connected,
                "backend": self._backend,
                "subscriptions": sorted(subscription_qos),
                "subscription_qos": dict(sorted(subscription_qos.items())),
                "offline_buffer_size": len(self._offline_buffer),
                "offline_buffer_capacity": self._offline_buffer.capacity,
                "offline_buffer_dropped": self._offline_buffer.dropped,
                "reconnect_attempts": self._reconnect_attempts,
            }

    def _connect_once(self) -> tuple[bool, bool]:
        try:
            validated = self._cfg.validated()
        except (TypeError, ValueError) as exc:
            self._report_error(str(exc))
            self._dispatch_callback(self.on_connect, False)
            return False, False
        self._cfg = validated

        try:
            mqtt = self._paho_module or _load_paho_module()
        except MQTTDependencyError as exc:
            self._report_error(str(exc))
            self._dispatch_callback(self.on_connect, False)
            return False, False

        with self._state_lock:
            stale_client = self._detach_client_locked()
            self._generation += 1
            generation = self._generation
            connect_event = threading.Event()
            self._connect_event = connect_event
            self._connect_result = None
        self._shutdown_paho(stale_client)

        client = None
        callback_reported_failure = False
        try:
            client = mqtt.Client(
                mqtt.CallbackAPIVersion.VERSION2,
                client_id=self._cfg.client_id,
                clean_session=self._cfg.clean_session,
                protocol=mqtt.MQTTv311,
                reconnect_on_failure=self._settings.auto_reconnect,
            )
            self._configure_paho_client(client)
            client.on_connect = (
                lambda current, userdata, flags, reason_code, properties: (
                    self._on_paho_connect(
                        generation,
                        connect_event,
                        current,
                        reason_code,
                    )
                )
            )
            client.on_disconnect = (
                lambda current, userdata, disconnect_flags, reason_code, properties: (
                    self._on_paho_disconnect(
                        generation,
                        current,
                        reason_code,
                    )
                )
            )
            client.on_message = lambda current, userdata, message: (
                self._on_paho_message(
                    generation,
                    current,
                    message,
                )
            )
            client.reconnect_delay_set(
                min_delay=max(1, int(round(self._settings.reconnect_base_sec))),
                max_delay=max(
                    1,
                    int(round(self._settings.reconnect_max_sec)),
                ),
            )

            with self._state_lock:
                if self._stop_evt.is_set() or generation != self._generation:
                    raise RuntimeError("MQTT 连接已取消")
                self._paho_client = client

            result = client.connect_async(
                self._cfg.host,
                self._cfg.port,
                self._cfg.keepalive,
            )
            if result not in (None, self._mqtt_success_code(mqtt)):
                raise RuntimeError(f"paho connect_async 返回错误码 {result}")
            loop_result = client.loop_start()
            if loop_result not in (None, self._mqtt_success_code(mqtt)):
                raise RuntimeError(f"paho loop_start 返回错误码 {loop_result}")

            self._wait_for_connect(connect_event)
            with self._state_lock:
                success = (
                    generation == self._generation
                    and self._paho_client is client
                    and self._connect_result is True
                    and self._connected
                )
                callback_reported_failure = (
                    generation == self._generation and self._connect_result is False
                )
            if success:
                return True, True
            if not self._stop_evt.is_set() and not callback_reported_failure:
                self._report_error(f"MQTT 连接超时: {self._cfg.host}:{self._cfg.port}")
                self._dispatch_callback(self.on_connect, False)
        except Exception as exc:
            if not self._stop_evt.is_set():
                self._report_error(f"MQTT 连接失败: {exc}")
                self._dispatch_callback(self.on_connect, False)
        self._discard_failed_client(generation, client)
        return False, not self._stop_evt.is_set()

    def _configure_paho_client(self, client: Any) -> None:
        configure_paho_client(client, self._cfg)

    def _wait_for_connect(self, event: threading.Event) -> None:
        deadline = time.monotonic() + self._settings.connect_wait_sec
        while not self._stop_evt.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0 or event.wait(min(remaining, 0.1)):
                return

    def _on_paho_connect(
        self,
        generation: int,
        connect_event: threading.Event,
        client: Any,
        reason_code: Any,
    ) -> None:
        code = _reason_code_value(reason_code)
        with self._state_lock:
            valid = (
                generation == self._generation
                and client is self._paho_client
                and not self._stop_evt.is_set()
            )
            if not valid:
                connect_event.set()
                return
            success = code == 0
            self._connect_result = success
            self._connected = success
            self._backend = "paho" if success else "none"
            if success:
                self._reconnect_attempts = 0
                self._connection_epoch += 1
                connection_epoch = self._connection_epoch
            else:
                connection_epoch = self._connection_epoch
        connect_event.set()

        if not success:
            message = f"MQTT Broker 拒绝连接，reason_code={reason_code}"
            self._report_error(message)
            self._dispatch_callback(self.on_connect, False)
            return

        logger.info(
            "[MQTT] 已连接 Broker: %s:%s",
            self._cfg.host,
            self._cfg.port,
        )
        self._start_post_connect_worker(
            generation,
            connection_epoch,
            client,
        )

    def _on_paho_disconnect(
        self,
        generation: int,
        client: Any,
        reason_code: Any,
    ) -> None:
        with self._state_lock:
            if (
                generation != self._generation
                or client is not self._paho_client
                or self._stop_evt.is_set()
            ):
                return
            was_connected = self._connected
            self._connected = False
            self._backend = "none"
        if not was_connected:
            return
        logger.warning("[MQTT] Broker 连接断开 reason_code=%s", reason_code)
        self._emit_status_event(
            "disconnected",
            f"Broker disconnected (reason_code={reason_code})",
        )
        self._dispatch_callback(self.on_disconnect)

    def _on_paho_message(
        self,
        generation: int,
        client: Any,
        message: Any,
    ) -> None:
        with self._state_lock:
            if (
                generation != self._generation
                or client is not self._paho_client
                or not self._connected
            ):
                return
        payload: Any
        try:
            text = bytes(message.payload).decode("utf-8")
        except UnicodeDecodeError:
            payload = bytes(message.payload)
        else:
            try:
                import json

                payload = json.loads(text)
            except json.JSONDecodeError:
                payload = text
        self._dispatch_callback(self.on_message, str(message.topic), payload)

    def _start_post_connect_worker(
        self,
        generation: int,
        connection_epoch: int,
        client: Any,
    ) -> None:
        def run() -> None:
            if not self._is_current_connection(
                generation,
                connection_epoch,
                client,
            ):
                return
            self._restore_subscriptions(client, connection_epoch)
            self._flush_offline_buffer()
            if not self._is_current_connection(
                generation,
                connection_epoch,
                client,
            ):
                return
            self._emit_status_event("connected", "Connected to MQTT Broker")
            self._dispatch_callback(self.on_connect, True)

        thread = threading.Thread(
            target=run,
            name="MQTTPostConnect",
            daemon=True,
        )
        with self._state_lock:
            self._post_connect_thread = thread
        thread.start()

    def _restore_subscriptions(
        self,
        client: Any,
        connection_epoch: int,
    ) -> None:
        self._subscriptions.restore(
            client=client,
            connection_epoch=connection_epoch,
            subscribe_call=self._paho_subscribe,
            is_current=self._is_subscription_connection_current,
            on_error=self._report_error,
        )

    def _paho_subscribe(self, client: Any, topic: str, qos: int) -> bool:
        try:
            result = client.subscribe(topic, qos)
            return self._result_code(result) == self._mqtt_success_code()
        except Exception as exc:
            logger.error("[MQTT] 订阅失败 %s: %s", topic, exc)
            return False

    def _paho_unsubscribe(self, client: Any, topic: str) -> bool:
        try:
            result = client.unsubscribe(topic)
            return self._result_code(result) == self._mqtt_success_code()
        except Exception as exc:
            logger.error("[MQTT] 取消订阅失败 %s: %s", topic, exc)
            return False

    def _publish_now(self, message: MQTTMessage, raw_payload: bytes) -> bool:
        with self._state_lock:
            client = self._paho_client if self._connected else None
        if client is None:
            return False
        try:
            info = client.publish(
                message.topic,
                raw_payload,
                qos=message.qos,
                retain=message.retain,
            )
            if self._result_code(info) != self._mqtt_success_code():
                return False
            if message.qos > 0:
                info.wait_for_publish(timeout=self._settings.publish_ack_timeout_sec)
                if hasattr(info, "is_published") and not info.is_published():
                    return False
            return True
        except Exception as exc:
            logger.error("[MQTT] 发布失败 %s: %s", message.topic, exc)
            return False

    def _enqueue_offline(self, message: MQTTMessage) -> bool:
        return self._offline_buffer.enqueue(message)

    def _flush_offline_buffer(self) -> None:
        if not self._flush_lock.acquire(blocking=False):
            return
        try:
            while True:
                with self._state_lock:
                    if not self._connected:
                        return
                message = self._offline_buffer.peek()
                if message is None:
                    return
                try:
                    payload = serialize_payload(message.payload)
                except (TypeError, ValueError) as exc:
                    self._report_error(str(exc))
                    return
                if not self._publish_now(message, payload):
                    return
                self._offline_buffer.pop_if_head(message)
        finally:
            self._flush_lock.release()

    def _start_reconnect(self) -> None:
        with self._state_lock:
            if self._stop_evt.is_set():
                return
            thread = self._reconnect_thread
            if thread is not None and thread.is_alive():
                return
            thread = threading.Thread(
                target=self._reconnect_loop,
                name="MQTTReconnect",
                daemon=True,
            )
            self._reconnect_thread = thread
        thread.start()

    def _reconnect_loop(self) -> None:
        logger.info("[MQTT] 自动重连线程已启动")
        while not self._stop_evt.is_set():
            with self._state_lock:
                if self._connected:
                    return
                attempts = self._reconnect_attempts
            delay = min(
                self._settings.reconnect_base_sec
                * (self._settings.reconnect_exp_base**attempts),
                self._settings.reconnect_max_sec,
            )
            delay += delay * random.uniform(
                0.0,
                self._settings.reconnect_jitter_ratio,
            )
            if self._stop_evt.wait(delay):
                break
            with self._state_lock:
                self._reconnect_attempts += 1
                attempt = self._reconnect_attempts
            self._emit_status_event(
                "reconnecting",
                f"Attempting reconnect {attempt}",
                {"attempt": attempt, "wait_sec": round(delay, 3)},
            )
            if self.connect():
                return
            if self._stop_evt.wait(self._settings.reconnect_check_interval_sec):
                break
        logger.info("[MQTT] 自动重连线程已退出")

    def _discard_failed_client(self, generation: int, client: Any) -> None:
        with self._state_lock:
            if generation == self._generation and self._paho_client is client:
                detached = self._detach_client_locked()
            else:
                detached = client
        self._shutdown_paho(detached)

    def _detach_client_locked(self) -> Any:
        self._generation += 1
        client = self._paho_client
        self._paho_client = None
        self._connected = False
        self._backend = "none"
        self._connect_result = False
        return client

    @staticmethod
    def _shutdown_paho(client: Any) -> None:
        shutdown_paho(client)

    def _is_current_connection(
        self,
        generation: int,
        connection_epoch: int,
        client: Any,
    ) -> bool:
        with self._state_lock:
            return (
                generation == self._generation
                and connection_epoch == self._connection_epoch
                and client is self._paho_client
                and self._connected
                and not self._stop_evt.is_set()
            )

    def _is_subscription_connection_current(
        self,
        client: Any,
        connection_epoch: int,
    ) -> bool:
        with self._state_lock:
            return (
                client is self._paho_client
                and self._connected
                and connection_epoch == self._connection_epoch
            )

    def _ensure_callback_worker(self) -> None:
        self._callback_dispatcher.start()

    def _dispatch_callback(
        self,
        callback: Optional[Callable[..., Any]],
        *args: Any,
    ) -> None:
        self._callback_dispatcher.dispatch(callback, *args)

    def _stop_callback_worker(self) -> None:
        self._callback_dispatcher.stop()

    def _join_thread(self, thread: Optional[threading.Thread]) -> None:
        if (
            thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=self._settings.disconnect_timeout_sec)
            if thread.is_alive():
                logger.warning("[MQTT] 后台线程未在超时内退出: %s", thread.name)

    def _report_error(self, message: str) -> None:
        logger.error("[MQTT] %s", message)
        self._dispatch_callback(self.on_error, message)

    def _emit_status_event(
        self,
        status: str,
        message: str,
        params: Optional[dict[str, Any]] = None,
    ) -> None:
        payload = {
            "action": "MQTT_STATUS",
            "status": status,
            "message": f"MQTT Gateway: {message}",
            "params": {
                "host": self._cfg.host,
                "port": self._cfg.port,
                "backend": self._backend,
                **(params or {}),
            },
        }
        try:
            event_bus.publish("SYSTEM_OP", payload, sender="MQTTGateway")
        except Exception as exc:
            logger.warning("Failed to publish MQTT status event: %s", exc)

    def _mqtt_success_code(self, mqtt: Any = None) -> int:
        return mqtt_success_code(mqtt or self._paho_module)

    @staticmethod
    def _result_code(result: Any) -> int:
        return result_code(result)


__all__ = [
    "MQTTClient",
    "MQTTConfig",
    "MQTTDependencyError",
    "MQTTMessage",
    "MQTTRuntimeSettings",
]
