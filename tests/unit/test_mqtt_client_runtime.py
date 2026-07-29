from __future__ import annotations

import builtins
import sys
import threading
import time
from types import ModuleType
from types import SimpleNamespace
from typing import Any

import pytest

from yolov8.core.protocols import mqtt_client as mqtt_module
from yolov8.core.protocols.mqtt_client import (
    MQTTClient,
    MQTTConfig,
    MQTTDependencyError,
)


def wait_until(predicate, timeout: float = 1.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    assert predicate()


def runtime_config(**overrides: Any) -> dict:
    values = {
        "auto_reconnect": False,
        "reconnect_sec": 0.0,
        "reconnect_max_sec": 0.0,
        "reconnect_exp_base": 1.0,
        "reconnect_jitter_ratio": 0.0,
        "reconnect_check_interval_sec": 0.01,
        "connect_wait_sec": 0.05,
        "publish_ack_timeout_sec": 0.05,
        "disconnect_timeout_sec": 0.2,
        "callback_queue_size": 16,
    }
    values.update(overrides)
    return {"mqtt": values}


class FakePublishInfo:
    def __init__(
        self,
        rc: int = 0,
        *,
        published: bool = True,
        wait_error: Exception | None = None,
    ) -> None:
        self.rc = rc
        self.published = published
        self.wait_error = wait_error
        self.wait_timeouts: list[float] = []

    def wait_for_publish(self, timeout: float) -> None:
        self.wait_timeouts.append(timeout)
        if self.wait_error:
            raise self.wait_error

    def is_published(self) -> bool:
        return self.published


class FakePahoClient:
    def __init__(self, module: "FakePahoModule", args: tuple, kwargs: dict):
        self.module = module
        self.args = args
        self.kwargs = kwargs
        self.on_connect = None
        self.on_disconnect = None
        self.on_message = None
        self.calls: list[tuple] = []
        self.publish_results: list[FakePublishInfo] = []
        self.subscribe_results: list[Any] = []
        self.unsubscribe_results: list[Any] = []

    def username_pw_set(self, username, password) -> None:
        self.calls.append(("auth", username, password))

    def tls_set(self, **kwargs) -> None:
        self.calls.append(("tls_set", kwargs))

    def tls_insecure_set(self, value) -> None:
        self.calls.append(("tls_insecure", value))

    def will_set(self, topic, **kwargs) -> None:
        self.calls.append(("will", topic, kwargs))

    def reconnect_delay_set(self, **kwargs) -> None:
        self.calls.append(("reconnect_delay", kwargs))
        if self.module.reconnect_delay_hook:
            self.module.reconnect_delay_hook()

    def connect_async(self, host, port, keepalive):
        self.calls.append(("connect_async", host, port, keepalive))
        if self.module.connect_error:
            raise self.module.connect_error
        return self.module.connect_rc

    def loop_start(self):
        self.calls.append(("loop_start",))
        if self.module.loop_error:
            raise self.module.loop_error
        if self.module.loop_rc not in (None, 0):
            return self.module.loop_rc
        behavior = self.module.behaviors[
            min(self.module.clients.index(self), len(self.module.behaviors) - 1)
        ]
        if behavior is not None:
            self.on_connect(
                self,
                None,
                {},
                SimpleNamespace(value=behavior),
                None,
            )
        return self.module.loop_rc

    def disconnect(self):
        self.calls.append(("disconnect",))
        return 0

    def loop_stop(self):
        self.calls.append(("loop_stop",))
        return 0

    def publish(self, topic, payload, qos, retain):
        self.calls.append(("publish", topic, payload, qos, retain))
        if self.publish_results:
            return self.publish_results.pop(0)
        return FakePublishInfo()

    def subscribe(self, topic, qos):
        self.calls.append(("subscribe", topic, qos))
        if self.subscribe_results:
            return self.subscribe_results.pop(0)
        return (0, len(self.calls))

    def unsubscribe(self, topic):
        self.calls.append(("unsubscribe", topic))
        if self.unsubscribe_results:
            return self.unsubscribe_results.pop(0)
        return (0, len(self.calls))


class FakePahoModule:
    MQTT_ERR_SUCCESS = 0
    MQTTv311 = 4
    CallbackAPIVersion = SimpleNamespace(VERSION2=2)

    def __init__(
        self,
        behaviors: list[int | None] | None = None,
        *,
        connect_rc: int | None = 0,
        loop_rc: int | None = 0,
        connect_error: Exception | None = None,
        loop_error: Exception | None = None,
        reconnect_delay_hook=None,
    ) -> None:
        self.behaviors = behaviors or [0]
        self.connect_rc = connect_rc
        self.loop_rc = loop_rc
        self.connect_error = connect_error
        self.loop_error = loop_error
        self.reconnect_delay_hook = reconnect_delay_hook
        self.clients: list[FakePahoClient] = []

    def Client(self, *args, **kwargs):
        client = FakePahoClient(self, args, kwargs)
        self.clients.append(client)
        return client


def build_client(
    module: FakePahoModule,
    *,
    config: MQTTConfig | None = None,
    settings: dict | None = None,
) -> MQTTClient:
    return MQTTClient(
        config or MQTTConfig(host="broker.local", port=1883, client_id="node-a"),
        config_manager=runtime_config(**(settings or {})),
        paho_module=module,
    )


def test_load_paho_reports_missing_and_legacy_versions(monkeypatch) -> None:
    original_import = builtins.__import__

    def missing_import(name, *args, **kwargs):
        if name == "paho.mqtt.client":
            raise ImportError("missing")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing_import)
    with pytest.raises(MQTTDependencyError, match="paho-mqtt"):
        mqtt_module._load_paho_module()

    monkeypatch.setattr(builtins, "__import__", original_import)
    paho_package = ModuleType("paho")
    mqtt_package = ModuleType("paho.mqtt")
    legacy_client = ModuleType("paho.mqtt.client")
    paho_package.mqtt = mqtt_package
    mqtt_package.client = legacy_client
    monkeypatch.setitem(sys.modules, "paho", paho_package)
    monkeypatch.setitem(sys.modules, "paho.mqtt", mqtt_package)
    monkeypatch.setitem(sys.modules, "paho.mqtt.client", legacy_client)
    with pytest.raises(MQTTDependencyError, match="版本过旧"):
        mqtt_module._load_paho_module()


def test_unified_config_loader_and_reason_code_fallback(monkeypatch) -> None:
    from yolov8.utils.common import env_config

    sentinel = object()
    monkeypatch.setattr(env_config, "get_config_manager", lambda: sentinel)
    assert mqtt_module._load_unified_config() is sentinel

    monkeypatch.setattr(
        env_config,
        "get_config_manager",
        lambda: (_ for _ in ()).throw(RuntimeError("config unavailable")),
    )
    assert mqtt_module._load_unified_config() is None
    assert mqtt_module._reason_code_value("2") == 2
    assert mqtt_module._reason_code_value(object()) == -1


def test_connect_configures_paho_v2_tls_auth_will_and_disconnects(
    tmp_path,
) -> None:
    ca_file = tmp_path / "ca.pem"
    ca_file.write_text("fixture", encoding="utf-8")
    module = FakePahoModule()
    config = MQTTConfig(
        host="broker.local",
        port=8883,
        client_id="node-secure",
        keepalive=20,
        username="operator",
        password="secret",
        use_tls=True,
        tls_ca_file=str(ca_file),
        tls_insecure=True,
        will_topic="nodes/node-secure/status",
        will_payload={"online": False},
        will_qos=1,
        will_retain=True,
    )
    client = build_client(module, config=config)
    connected: list[bool] = []
    disconnected = threading.Event()
    client.on_connect = connected.append
    client.on_disconnect = disconnected.set

    assert client.connect() is True
    fake = module.clients[0]
    wait_until(lambda: connected == [True])
    assert fake.args == (module.CallbackAPIVersion.VERSION2,)
    assert fake.kwargs["protocol"] == module.MQTTv311
    assert fake.kwargs["reconnect_on_failure"] is False
    assert ("auth", "operator", "secret") in fake.calls
    assert any(call[0] == "tls_set" for call in fake.calls)
    assert ("tls_insecure", True) in fake.calls
    will_call = next(call for call in fake.calls if call[0] == "will")
    assert will_call[1] == "nodes/node-secure/status"
    assert will_call[2]["payload"] == b'{"online": false}'
    assert client.get_status()["backend"] == "paho"

    client.disconnect()

    assert disconnected.wait(1)
    assert client.is_connected is False
    assert client.get_status()["backend"] == "none"
    assert fake.calls.index(("disconnect",)) < fake.calls.index(("loop_stop",))


def test_connect_is_idempotent_close_alias_and_can_reopen() -> None:
    module = FakePahoModule()
    client = build_client(module)

    assert client.connect()
    assert client.connect()
    assert len(module.clients) == 1
    client.close()
    assert client.is_connected is False

    assert client.connect()
    assert len(module.clients) == 2
    client.disconnect()


@pytest.mark.parametrize(
    ("module", "expected_error"),
    [
        (FakePahoModule([5]), "拒绝连接"),
        (FakePahoModule([None]), "连接超时"),
        (FakePahoModule(connect_rc=4), "connect_async"),
        (FakePahoModule(loop_rc=4), "loop_start"),
        (FakePahoModule(connect_error=OSError("offline")), "offline"),
        (FakePahoModule(loop_error=RuntimeError("loop failed")), "loop failed"),
    ],
)
def test_connect_failures_are_reported_and_cleaned(
    module: FakePahoModule,
    expected_error: str,
) -> None:
    client = build_client(module)
    errors: list[str] = []
    outcomes: list[bool] = []
    client.on_error = errors.append
    client.on_connect = outcomes.append

    assert client.connect() is False

    wait_until(lambda: bool(errors))
    wait_until(lambda: outcomes == [False])
    assert expected_error in errors[-1]
    assert client.is_connected is False
    assert client._paho_client is None
    assert client._callback_dispatcher.thread is None
    fake = module.clients[0]
    assert ("disconnect",) in fake.calls
    assert ("loop_stop",) in fake.calls


def test_invalid_config_and_dependency_failure_do_not_start_reconnect(
    monkeypatch,
) -> None:
    invalid = MQTTClient(
        MQTTConfig(host="", port=0),
        config_manager=runtime_config(auto_reconnect=True),
        paho_module=FakePahoModule(),
    )
    assert invalid.connect() is False
    assert invalid._reconnect_thread is None
    assert invalid._callback_dispatcher.thread is None

    dependency = MQTTClient(
        MQTTConfig(host="broker.local", port=1883),
        config_manager=runtime_config(auto_reconnect=True),
    )
    monkeypatch.setattr(
        mqtt_module,
        "_load_paho_module",
        lambda: (_ for _ in ()).throw(MQTTDependencyError("missing runtime")),
    )
    assert dependency.connect() is False
    assert dependency._reconnect_thread is None
    assert dependency._callback_dispatcher.thread is None


def test_cancelled_connect_still_cleans_unattached_paho_client() -> None:
    module = FakePahoModule()
    client = build_client(module)

    def cancel_attempt() -> None:
        client._stop_evt.set()
        with client._state_lock:
            client._generation += 1

    module.reconnect_delay_hook = cancel_attempt

    assert client.connect() is False
    fake = module.clients[0]
    assert ("connect_async", "broker.local", 1883, 60) not in fake.calls
    assert ("disconnect",) in fake.calls
    assert ("loop_stop",) in fake.calls
    assert client._paho_client is None


def test_publish_serializes_payload_waits_for_qos_and_buffers_failures() -> None:
    module = FakePahoModule()
    client = build_client(
        module,
        settings={"offline_buffer_max_size": 3},
    )
    assert client.connect()
    fake = module.clients[0]
    qos_one = FakePublishInfo()
    fake.publish_results.extend(
        [
            FakePublishInfo(),
            qos_one,
            FakePublishInfo(rc=4),
            FakePublishInfo(rc=4),
        ]
    )

    assert client.publish("factory/json", {"ok": True}, qos=0)
    assert client.publish("factory/qos1", "ack", qos=1)
    assert client.publish("factory/buffered", b"retry", qos=0)

    publishes = [call for call in fake.calls if call[0] == "publish"]
    assert publishes[0][2] == b'{"ok": true}'
    assert publishes[1][2] == b"ack"
    assert qos_one.wait_timeouts == [0.05]
    assert client.get_status()["offline_buffer_size"] == 1
    client.disconnect()


def test_publish_rejects_invalid_input_and_unpublished_ack_is_buffered() -> None:
    module = FakePahoModule()
    client = build_client(module)
    errors: list[str] = []
    client.on_error = errors.append
    assert client.connect()
    module.clients[0].publish_results.append(FakePublishInfo(published=False))

    assert client.publish("factory/#", "bad") is False
    assert client.publish("factory/qos", "pending", qos=1) is True
    wait_until(lambda: bool(errors))
    assert client.get_status()["offline_buffer_size"] == 1
    client.disconnect()


def test_publish_preserves_buffer_order_and_handles_paho_exceptions() -> None:
    module = FakePahoModule()
    client = build_client(module)
    assert client.connect()
    fake = module.clients[0]
    wait_until(
        lambda: (
            client._post_connect_thread is not None
            and not client._post_connect_thread.is_alive()
        )
    )
    assert client._offline_buffer.enqueue(mqtt_module.MQTTMessage("factory/first", "1"))
    fake.publish_results.extend([FakePublishInfo(), FakePublishInfo()])

    assert client.publish("factory/second", "2")
    assert [call[1] for call in fake.calls if call[0] == "publish"][-2:] == [
        "factory/first",
        "factory/second",
    ]
    assert len(client._offline_buffer) == 0

    fake.publish_results.append(FakePublishInfo(wait_error=TimeoutError("ack timeout")))
    assert client.publish("factory/retry", "3", qos=1)
    assert len(client._offline_buffer) == 1
    client.disconnect()
    assert (
        client._publish_now(
            mqtt_module.MQTTMessage("factory/direct", "4"),
            b"4",
        )
        is False
    )


def test_offline_buffer_zero_reject_and_drop_oldest_policies() -> None:
    disabled = build_client(
        FakePahoModule(),
        settings={"offline_buffer_max_size": 0},
    )
    assert disabled.publish("factory/zero", "value") is False
    assert disabled.get_status()["offline_buffer_dropped"] == 1

    buffered = build_client(
        FakePahoModule(),
        settings={
            "offline_buffer_max_size": 2,
            "offline_buffer_overflow_policy": "drop_oldest",
        },
    )
    assert buffered.publish("factory/one", "1")
    assert buffered.publish("factory/two", "2")
    assert buffered.publish("factory/three", "3")
    assert [item.topic for item in buffered._offline_buffer.snapshot()] == [
        "factory/two",
        "factory/three",
    ]
    assert buffered.get_status()["offline_buffer_dropped"] == 1


def test_buffer_flush_preserves_failed_head_and_drains_in_order() -> None:
    module = FakePahoModule()
    client = build_client(module)
    assert client.publish("factory/one", "1")
    assert client.publish("factory/two", "2")
    first_client_result = FakePublishInfo(rc=4)
    original_factory = module.Client

    def client_factory(*args, **kwargs):
        fake = original_factory(*args, **kwargs)
        fake.publish_results.extend(
            [first_client_result, FakePublishInfo(), FakePublishInfo()]
        )
        return fake

    module.Client = client_factory
    assert client.connect()
    fake = module.clients[0]
    wait_until(lambda: client._post_connect_thread is not None)
    client._post_connect_thread.join(1)
    assert [item.topic for item in client._offline_buffer.snapshot()] == [
        "factory/one",
        "factory/two",
    ]

    client._flush_offline_buffer()
    assert client.get_status()["offline_buffer_size"] == 0
    published_topics = [call[1] for call in fake.calls if call[0] == "publish"]
    assert published_topics[-3:] == [
        "factory/one",
        "factory/one",
        "factory/two",
    ]
    client.disconnect()


def test_subscriptions_restore_qos_and_unsubscribe_rolls_back_on_failure() -> None:
    module = FakePahoModule()
    client = build_client(module)
    assert client.subscribe("factory/#", 0)
    assert client.subscribe("factory/#", 2)
    assert client.subscribe("commands/+", 1)
    assert client.connect()
    fake = module.clients[0]
    wait_until(
        lambda: len([call for call in fake.calls if call[0] == "subscribe"]) == 2
    )
    assert ("subscribe", "factory/#", 2) in fake.calls
    assert ("subscribe", "commands/+", 1) in fake.calls

    fake.unsubscribe_results.append((4, 1))
    assert client.unsubscribe("factory/#") is False
    assert client.get_status()["subscription_qos"]["factory/#"] == 2
    assert client.unsubscribe("factory/#") is True
    assert "factory/#" not in client.get_status()["subscriptions"]
    assert client.unsubscribe("missing/topic") is False
    client.disconnect()


def test_subscription_validation_offline_paths_and_exception_rollbacks() -> None:
    offline = build_client(FakePahoModule())
    assert offline.subscribe("bad/#/tail") is False
    assert offline.unsubscribe("bad/#/tail") is False
    assert offline.subscribe("factory/offline", 1)
    assert offline.unsubscribe("factory/offline")

    module = FakePahoModule()
    client = build_client(module)
    assert client.connect()
    fake = module.clients[0]
    fake.subscribe_results.append((4, 1))
    assert client.subscribe("factory/new", 1) is False
    assert "factory/new" not in client.get_status()["subscriptions"]

    assert client.subscribe("factory/existing", 1)
    applied_epoch = client._subscriptions.applied_snapshot()["factory/existing"]
    fake.subscribe_results.append((4, 2))
    assert client.subscribe("factory/existing", 2) is False
    assert client.get_status()["subscription_qos"]["factory/existing"] == 1
    assert client._subscriptions.applied_snapshot()["factory/existing"] == applied_epoch

    client._subscriptions._applied_epoch.pop("factory/existing")
    fake.subscribe_results.append((4, 3))
    assert client.subscribe("factory/existing", 2) is False
    assert "factory/existing" not in client._subscriptions.applied_snapshot()

    original_subscribe = fake.subscribe
    fake.subscribe = lambda *_args: (_ for _ in ()).throw(OSError("sub failed"))
    assert client.subscribe("factory/exception", 0) is False
    fake.subscribe = original_subscribe

    original_unsubscribe = fake.unsubscribe
    fake.unsubscribe = lambda *_args: (_ for _ in ()).throw(OSError("unsub failed"))
    assert client.unsubscribe("factory/existing") is False
    assert "factory/existing" in client.get_status()["subscriptions"]
    fake.unsubscribe = original_unsubscribe
    client.disconnect()


def test_subscription_success_on_stale_connection_remains_registered() -> None:
    module = FakePahoModule()
    client = build_client(module)
    assert client.connect()
    fake = module.clients[0]

    def stale_after_subscribe(topic, qos):
        fake.calls.append(("subscribe", topic, qos))
        with client._state_lock:
            client._connected = False
        return (0, 1)

    fake.subscribe = stale_after_subscribe
    assert client.subscribe("factory/race", 1)
    assert "factory/race" in client.get_status()["subscriptions"]
    assert "factory/race" not in client._subscriptions.applied_snapshot()
    client.disconnect()


def test_reconnect_callback_restores_subscription_and_flushes_buffer() -> None:
    module = FakePahoModule()
    client = build_client(module)
    received_disconnect = threading.Event()
    client.on_disconnect = received_disconnect.set
    assert client.subscribe("factory/#", 1)
    assert client.connect()
    fake = module.clients[0]
    wait_until(lambda: ("subscribe", "factory/#", 1) in fake.calls)

    fake.on_disconnect(fake, None, {}, SimpleNamespace(value=7), None)
    assert received_disconnect.wait(1)
    assert client.publish("factory/offline", "queued")
    assert client.get_status()["offline_buffer_size"] == 1

    fake.on_connect(fake, None, {}, SimpleNamespace(value=0), None)
    wait_until(lambda: client.get_status()["offline_buffer_size"] == 0)
    subscriptions = [
        call for call in fake.calls if call == ("subscribe", "factory/#", 1)
    ]
    assert len(subscriptions) == 2
    client.disconnect()


def test_message_callbacks_parse_json_text_and_binary_and_isolate_errors() -> None:
    module = FakePahoModule()
    client = build_client(module)
    received: list[tuple[str, Any]] = []
    first = True

    def callback(topic, payload):
        nonlocal first
        if first:
            first = False
            raise RuntimeError("user callback failed")
        received.append((topic, payload))

    client.on_message = callback
    assert client.connect()
    fake = module.clients[0]
    fake.on_message(fake, None, SimpleNamespace(topic="a", payload=b'{"ok": true}'))
    fake.on_message(fake, None, SimpleNamespace(topic="b", payload=b"text"))
    fake.on_message(fake, None, SimpleNamespace(topic="c", payload=b"\xff"))

    wait_until(lambda: len(received) == 2)
    assert received == [("b", "text"), ("c", b"\xff")]
    old_callback = fake.on_message
    client.disconnect()
    old_callback(fake, None, SimpleNamespace(topic="stale", payload=b"ignored"))
    assert len(received) == 2


def test_stale_connect_disconnect_and_post_connect_callbacks_are_ignored() -> None:
    module = FakePahoModule()
    client = build_client(module)
    connected: list[bool] = []
    disconnected: list[bool] = []
    client.on_connect = connected.append
    client.on_disconnect = lambda: disconnected.append(True)
    assert client.connect()
    fake = module.clients[0]
    wait_until(lambda: connected == [True])
    stale_connect = fake.on_connect
    stale_disconnect = fake.on_disconnect
    client.disconnect()

    stale_connect(fake, None, {}, SimpleNamespace(value=0), None)
    stale_disconnect(fake, None, {}, SimpleNamespace(value=7), None)
    assert connected == [True]
    assert disconnected == [True]

    client._start_post_connect_worker(
        client._generation - 1,
        client._connection_epoch,
        fake,
    )
    client._post_connect_thread.join(1)
    assert connected == [True]


def test_post_connect_worker_stops_when_connection_changes_during_restore(
    monkeypatch,
) -> None:
    module = FakePahoModule()
    client = build_client(module)
    assert client.connect()
    wait_until(
        lambda: (
            client._post_connect_thread is not None
            and not client._post_connect_thread.is_alive()
        )
    )
    fake = module.clients[0]

    def invalidate_connection(_client, _epoch):
        with client._state_lock:
            client._connected = False

    monkeypatch.setattr(client, "_restore_subscriptions", invalidate_connection)
    client._start_post_connect_worker(
        client._generation,
        client._connection_epoch,
        fake,
    )
    client._post_connect_thread.join(1)
    assert client.is_connected is False
    client.disconnect()


def test_disconnect_callback_before_connected_is_ignored() -> None:
    module = FakePahoModule()
    client = build_client(module)
    assert client.connect()
    fake = module.clients[0]
    client._connected = False
    fake.on_disconnect(fake, None, {}, SimpleNamespace(value=7), None)
    assert client.get_status()["backend"] == "none"
    client.disconnect()


def test_restore_subscription_failure_reports_error() -> None:
    module = FakePahoModule()
    original_factory = module.Client

    def client_factory(*args, **kwargs):
        fake = original_factory(*args, **kwargs)
        fake.subscribe_results.append((4, 1))
        return fake

    module.Client = client_factory
    client = build_client(module)
    errors: list[str] = []
    client.on_error = errors.append
    assert client.subscribe("factory/restore", 1)
    assert client.connect()
    wait_until(lambda: any("恢复订阅失败" in error for error in errors))
    assert "factory/restore" not in client._subscriptions.applied_snapshot()
    client.disconnect()


def test_flush_lock_and_invalid_buffer_payload_are_handled() -> None:
    module = FakePahoModule()
    client = build_client(module)
    errors: list[str] = []
    client.on_error = errors.append
    assert client.connect()
    client._flush_lock.acquire()
    try:
        client._flush_offline_buffer()
    finally:
        client._flush_lock.release()

    invalid = mqtt_module.MQTTMessage("factory/invalid", ["not-supported"])
    assert client._offline_buffer.enqueue(invalid)
    client._flush_offline_buffer()
    wait_until(lambda: bool(errors))
    assert len(client._offline_buffer) == 1
    client.disconnect()
    client._flush_offline_buffer()


def test_initial_failure_reconnects_with_a_new_client_and_can_be_cancelled() -> None:
    module = FakePahoModule([None, 0])
    client = build_client(
        module,
        settings={
            "auto_reconnect": True,
            "connect_wait_sec": 0.02,
            "reconnect_check_interval_sec": 0.005,
        },
    )

    assert client.connect() is False
    wait_until(lambda: client.is_connected, timeout=1.0)
    assert len(module.clients) >= 2
    assert module.clients[0].kwargs["reconnect_on_failure"] is True
    assert client.get_status()["reconnect_attempts"] == 0

    client.disconnect()
    assert client._reconnect_thread is None
    assert client._post_connect_thread is None
    assert client._paho_client is None


def test_reconnect_start_guards_and_retry_wait_can_be_cancelled(
    monkeypatch,
) -> None:
    stopped = build_client(FakePahoModule())
    stopped._start_reconnect()
    assert stopped._reconnect_thread is None

    connected = build_client(FakePahoModule())
    connected._stop_evt.clear()
    connected._connected = True
    connected._reconnect_loop()
    assert connected._reconnect_attempts == 0
    connected.disconnect()

    module = FakePahoModule([None, None, None])
    retrying = build_client(
        module,
        settings={
            "auto_reconnect": True,
            "connect_wait_sec": 0.01,
            "reconnect_check_interval_sec": 0.2,
        },
    )
    assert retrying.connect() is False
    first_thread = retrying._reconnect_thread
    retrying._start_reconnect()
    assert retrying._reconnect_thread is first_thread
    wait_until(lambda: len(module.clients) >= 2)
    retrying.disconnect()
    assert retrying._reconnect_thread is None

    delayed = build_client(
        FakePahoModule(),
        settings={
            "auto_reconnect": True,
            "reconnect_sec": 1.0,
            "reconnect_max_sec": 1.0,
        },
    )
    delayed._stop_evt.clear()
    wait_entered = threading.Event()
    original_wait = delayed._stop_evt.wait

    def tracked_wait(timeout):
        wait_entered.set()
        return original_wait(timeout)

    monkeypatch.setattr(delayed._stop_evt, "wait", tracked_wait)
    delayed._start_reconnect()
    assert wait_entered.wait(1)
    delayed._stop_evt.set()
    delayed._reconnect_thread.join(1)
    assert not delayed._reconnect_thread.is_alive()


def test_disconnect_is_idempotent_and_context_manager_closes_client() -> None:
    module = FakePahoModule()
    with build_client(module) as client:
        assert client.connect()
    client.disconnect()
    assert client.is_connected is False
    assert client._callback_dispatcher.thread is None


def test_user_callback_queue_drains_before_disconnect_returns() -> None:
    module = FakePahoModule()
    client = build_client(module)
    calls: list[str] = []
    assert client.connect()
    client.on_disconnect = lambda: calls.append("disconnected")

    client.disconnect()

    assert calls == ["disconnected"]


def test_cleanup_event_bus_and_result_code_defensive_paths(
    monkeypatch,
) -> None:
    client = build_client(FakePahoModule())

    class BrokenPahoClient:
        def disconnect(self):
            raise OSError("disconnect failed")

        def loop_stop(self):
            raise RuntimeError("loop stop failed")

    client._shutdown_paho(None)
    client._shutdown_paho(BrokenPahoClient())

    published = []
    monkeypatch.setattr(
        mqtt_module.event_bus,
        "publish",
        lambda *args, **kwargs: published.append((args, kwargs)),
    )
    client._emit_status_event("testing", "message", {"attempt": 2})
    assert published[0][0][0] == "SYSTEM_OP"
    assert published[0][0][1]["params"]["attempt"] == 2

    monkeypatch.setattr(
        mqtt_module.event_bus,
        "publish",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            RuntimeError("event bus failed")
        ),
    )
    client._emit_status_event("testing", "message")

    monkeypatch.setattr(
        mqtt_module,
        "_load_paho_module",
        lambda: (_ for _ in ()).throw(MQTTDependencyError("missing")),
    )
    client._paho_module = None
    assert client._mqtt_success_code() == 0
    assert client._result_code(("0", 1)) == 0
    assert client._result_code(SimpleNamespace(rc="bad")) == -1


def test_join_thread_timeout_does_not_block_shutdown() -> None:
    client = build_client(
        FakePahoModule(),
        settings={"disconnect_timeout_sec": 0.01},
    )
    release = threading.Event()
    thread = threading.Thread(target=release.wait, args=(1,), daemon=True)
    thread.start()

    client._join_thread(thread)

    assert thread.is_alive()
    release.set()
    thread.join(1)
