from __future__ import annotations

from yolov8.core.protocols.mqtt_subscriptions import SubscriptionRegistry


def test_subscription_registry_offline_add_remove_and_missing_topic() -> None:
    registry = SubscriptionRegistry()

    def is_current(_client, _epoch):
        return True

    def subscribe_call(_client, _topic, _qos):
        return True

    def unsubscribe_call(_client, _topic):
        return True

    assert registry.subscribe(
        "factory/offline",
        1,
        client=None,
        connection_epoch=0,
        subscribe_call=subscribe_call,
        is_current=is_current,
    )
    assert registry.snapshot() == {"factory/offline": 1}
    assert registry.applied_snapshot() == {}
    assert (
        registry.unsubscribe(
            "missing/topic",
            client=None,
            unsubscribe_call=unsubscribe_call,
        )
        is False
    )
    assert registry.unsubscribe(
        "factory/offline",
        client=None,
        unsubscribe_call=unsubscribe_call,
    )
    assert registry.snapshot() == {}


def test_subscription_registry_marks_only_current_connection() -> None:
    registry = SubscriptionRegistry()
    client = object()

    assert registry.subscribe(
        "factory/current",
        2,
        client=client,
        connection_epoch=3,
        subscribe_call=lambda *_args: True,
        is_current=lambda current, epoch: current is client and epoch == 3,
    )
    assert registry.applied_snapshot() == {"factory/current": 3}

    assert registry.subscribe(
        "factory/stale",
        1,
        client=client,
        connection_epoch=4,
        subscribe_call=lambda *_args: True,
        is_current=lambda *_args: False,
    )
    assert "factory/stale" not in registry.applied_snapshot()


def test_subscription_registry_rolls_back_new_and_updated_failures() -> None:
    registry = SubscriptionRegistry()
    client = object()

    def current(*_args):
        return True

    assert (
        registry.subscribe(
            "factory/new",
            1,
            client=client,
            connection_epoch=1,
            subscribe_call=lambda *_args: False,
            is_current=current,
        )
        is False
    )
    assert registry.snapshot() == {}

    assert registry.subscribe(
        "factory/existing",
        1,
        client=client,
        connection_epoch=1,
        subscribe_call=lambda *_args: True,
        is_current=current,
    )
    assert (
        registry.subscribe(
            "factory/existing",
            2,
            client=client,
            connection_epoch=1,
            subscribe_call=lambda *_args: False,
            is_current=current,
        )
        is False
    )
    assert registry.snapshot()["factory/existing"] == 1
    assert registry.applied_snapshot()["factory/existing"] == 1

    registry._applied_epoch.pop("factory/existing")
    assert (
        registry.subscribe(
            "factory/existing",
            2,
            client=client,
            connection_epoch=1,
            subscribe_call=lambda *_args: False,
            is_current=current,
        )
        is False
    )
    assert "factory/existing" not in registry.applied_snapshot()


def test_subscription_registry_unsubscribe_success_and_failure_rollback() -> None:
    registry = SubscriptionRegistry()
    client = object()
    kwargs = {
        "client": client,
        "connection_epoch": 2,
        "subscribe_call": lambda *_args: True,
        "is_current": lambda *_args: True,
    }
    assert registry.subscribe("factory/topic", 1, **kwargs)

    assert (
        registry.unsubscribe(
            "factory/topic",
            client=client,
            unsubscribe_call=lambda *_args: False,
        )
        is False
    )
    assert registry.snapshot() == {"factory/topic": 1}
    assert registry.applied_snapshot() == {"factory/topic": 2}

    registry._applied_epoch.clear()
    assert (
        registry.unsubscribe(
            "factory/topic",
            client=client,
            unsubscribe_call=lambda *_args: False,
        )
        is False
    )
    assert registry.applied_snapshot() == {}

    assert registry.unsubscribe(
        "factory/topic",
        client=client,
        unsubscribe_call=lambda *_args: True,
    )
    assert registry.snapshot() == {}


def test_subscription_registry_restore_skips_applied_and_reports_failures() -> None:
    registry = SubscriptionRegistry()
    client = object()
    offline_kwargs = {
        "client": None,
        "connection_epoch": 0,
        "subscribe_call": lambda *_args: True,
        "is_current": lambda *_args: True,
    }
    assert registry.subscribe("factory/good", 1, **offline_kwargs)
    assert registry.subscribe("factory/bad", 2, **offline_kwargs)
    calls = []
    errors = []

    registry.restore(
        client=client,
        connection_epoch=5,
        subscribe_call=lambda _client, topic, qos: (
            calls.append((topic, qos)) or topic != "factory/bad"
        ),
        is_current=lambda *_args: True,
        on_error=errors.append,
    )

    assert calls == [("factory/good", 1), ("factory/bad", 2)]
    assert registry.applied_snapshot() == {"factory/good": 5}
    assert errors == ["MQTT 重连后恢复订阅失败: factory/bad"]

    calls.clear()
    registry.restore(
        client=client,
        connection_epoch=5,
        subscribe_call=lambda _client, topic, qos: calls.append((topic, qos)) or True,
        is_current=lambda *_args: True,
        on_error=errors.append,
    )
    assert calls == [("factory/bad", 2)]
    assert registry.applied_snapshot()["factory/bad"] == 5


def test_subscription_registry_restore_rechecks_connection_and_qos() -> None:
    registry = SubscriptionRegistry()
    client = object()
    assert registry.subscribe(
        "factory/race",
        0,
        client=None,
        connection_epoch=0,
        subscribe_call=lambda *_args: True,
        is_current=lambda *_args: True,
    )

    registry.restore(
        client=client,
        connection_epoch=7,
        subscribe_call=lambda *_args: True,
        is_current=lambda *_args: False,
        on_error=lambda _message: None,
    )
    assert registry.applied_snapshot() == {}

    def update_qos_during_restore(_client, topic, _qos):
        registry.subscribe(
            topic,
            2,
            client=None,
            connection_epoch=7,
            subscribe_call=lambda *_args: True,
            is_current=lambda *_args: True,
        )
        return True

    registry.restore(
        client=client,
        connection_epoch=7,
        subscribe_call=update_qos_during_restore,
        is_current=lambda *_args: True,
        on_error=lambda _message: None,
    )
    assert registry.snapshot()["factory/race"] == 2
    assert registry.applied_snapshot() == {}
