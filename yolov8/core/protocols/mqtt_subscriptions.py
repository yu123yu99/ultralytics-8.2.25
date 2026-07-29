"""Connection-aware MQTT subscription registry."""

from __future__ import annotations

import threading
from typing import Any, Callable

SubscribeCall = Callable[[Any, str, int], bool]
UnsubscribeCall = Callable[[Any, str], bool]
ConnectionCheck = Callable[[Any, int], bool]
ErrorCallback = Callable[[str], None]


class SubscriptionRegistry:
    """Tracks desired subscriptions and the connection epoch applying them."""

    def __init__(self) -> None:
        self._desired: dict[str, int] = {}
        self._applied_epoch: dict[str, int] = {}
        self._lock = threading.RLock()

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return dict(self._desired)

    def applied_snapshot(self) -> dict[str, int]:
        with self._lock:
            return dict(self._applied_epoch)

    def subscribe(
        self,
        topic: str,
        qos: int,
        *,
        client: Any,
        connection_epoch: int,
        subscribe_call: SubscribeCall,
        is_current: ConnectionCheck,
    ) -> bool:
        with self._lock:
            previous = self._desired.get(topic)
            previous_epoch = self._applied_epoch.get(topic)
            self._desired[topic] = qos
            if client is None:
                return True

            if subscribe_call(client, topic, qos):
                if is_current(client, connection_epoch):
                    self._applied_epoch[topic] = connection_epoch
                return True

            if previous is None:
                self._desired.pop(topic, None)
                self._applied_epoch.pop(topic, None)
            else:
                self._desired[topic] = previous
                if previous_epoch is None:
                    self._applied_epoch.pop(topic, None)
                else:
                    self._applied_epoch[topic] = previous_epoch
            return False

    def unsubscribe(
        self,
        topic: str,
        *,
        client: Any,
        unsubscribe_call: UnsubscribeCall,
    ) -> bool:
        with self._lock:
            previous = self._desired.pop(topic, None)
            previous_epoch = self._applied_epoch.pop(topic, None)
            if previous is None:
                return False
            if client is None:
                return True
            if unsubscribe_call(client, topic):
                return True

            self._desired[topic] = previous
            if previous_epoch is not None:
                self._applied_epoch[topic] = previous_epoch
            return False

    def restore(
        self,
        *,
        client: Any,
        connection_epoch: int,
        subscribe_call: SubscribeCall,
        is_current: ConnectionCheck,
        on_error: ErrorCallback,
    ) -> None:
        with self._lock:
            pending = [
                (topic, qos)
                for topic, qos in self._desired.items()
                if self._applied_epoch.get(topic) != connection_epoch
            ]
            for topic, qos in pending:
                if not subscribe_call(client, topic, qos):
                    on_error(f"MQTT 重连后恢复订阅失败: {topic}")
                    continue
                if (
                    is_current(client, connection_epoch)
                    and self._desired.get(topic) == qos
                ):
                    self._applied_epoch[topic] = connection_epoch


__all__ = ["SubscriptionRegistry"]
