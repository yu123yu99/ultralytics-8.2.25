import threading
import time

import pytest

from yolov8.apps import notification_hub as notification_module


def _config(**notification):
    return {"notification": notification}


def test_notification_hub_reports_channel_readiness():
    hub = notification_module.NotificationHub(
        _config(
            wxwork={"enabled": True, "webhook_url": "https://wx.example"},
            dingtalk={"enabled": True, "webhook_url": ""},
            smtp={"enabled": False},
        )
    )

    assert hub.channel_readiness() == {
        "wxwork": True,
        "dingtalk": False,
        "smtp": None,
    }
    assert hub.has_ready_channel() is True


def test_notification_hub_send_returns_acceptance_and_force_bypasses_throttle(
    monkeypatch,
):
    hub = notification_module.NotificationHub(
        _config(
            cooldown_min=5.0,
            wxwork={"enabled": True, "webhook_url": "https://wx.example"},
            dingtalk={"enabled": False},
            smtp={"enabled": False},
        )
    )
    submitted = []
    monkeypatch.setattr(
        hub._dispatcher,
        "submit",
        lambda task: submitted.append(task) or True,
    )

    assert hub.send(rule_id="guard_1", rule_name="test") is True
    assert hub.send(rule_id="guard_1", rule_name="test") is False
    assert hub.send(rule_id="guard_1", force=True, rule_name="test") is True
    assert len(submitted) == 2
    assert hub.close()


def test_notification_hub_can_throttle_same_rule_per_camera(monkeypatch):
    hub = notification_module.NotificationHub(
        _config(
            cooldown_min=5.0,
            wxwork={"enabled": True, "webhook_url": "https://wx.example"},
            dingtalk={"enabled": False},
            smtp={"enabled": False},
        )
    )
    submitted = []
    monkeypatch.setattr(
        hub._dispatcher,
        "submit",
        lambda task: submitted.append(task) or True,
    )

    assert hub.send(rule_id="guard", throttle_key="guard:camera:0") is True
    assert hub.send(rule_id="guard", throttle_key="guard:camera:1") is True
    assert hub.send(rule_id="guard", throttle_key="guard:camera:0") is False
    assert len(submitted) == 2
    assert hub.close()


def test_notification_hub_rejects_send_without_ready_channel(monkeypatch):
    hub = notification_module.NotificationHub(
        _config(
            wxwork={"enabled": True, "webhook_url": ""},
            dingtalk={"enabled": False},
            smtp={"enabled": False},
        )
    )

    assert hub.send(rule_id="guard_1", rule_name="test") is False
    assert hub.get_delivery_stats()["live_workers"] == 0
    assert hub.close()


def test_notification_hub_reports_results_for_selected_channels(monkeypatch):
    clock = iter((10.0, 10.25))
    monkeypatch.setattr(notification_module.time, "perf_counter", lambda: next(clock))
    hub = notification_module.NotificationHub(
        _config(
            wxwork={"enabled": True, "webhook_url": "https://wx.example"},
            dingtalk={"enabled": True, "webhook_url": "https://dd.example"},
            smtp={"enabled": False},
        )
    )
    calls = []
    monkeypatch.setattr(hub, "_send_wxwork", lambda _msg: calls.append("wxwork") or True)
    monkeypatch.setattr(hub, "_send_dingtalk", lambda _msg: calls.append("dingtalk") or False)
    def _submit_immediately(task):
        task.run()
        return True

    monkeypatch.setattr(hub._dispatcher, "submit", _submit_immediately)
    results = []

    accepted = hub.send(
        rule_id="guard_2",
        channels=("dingtalk",),
        on_complete=results.append,
        rule_name="test",
    )

    assert accepted is True
    assert calls == ["dingtalk"]
    assert results == [{"dingtalk": False}]
    assert results[0].channel_latency_ms == {"dingtalk": 250.0}
    assert hub.close()


def test_notification_hub_smtp_starttls_can_use_unauthenticated_relay(monkeypatch):
    calls = []

    class _SmtpClient:
        def __init__(self, host, port, timeout):
            calls.append(("connect", host, port, timeout))

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def starttls(self, *, context):
            calls.append(("starttls", context.verify_mode))

        def login(self, username, password):
            calls.append(("login", username, password))

        def sendmail(self, sender, recipients, message):
            calls.append(("sendmail", sender, tuple(recipients), bool(message)))

    monkeypatch.setattr(notification_module.smtplib, "SMTP", _SmtpClient)
    monkeypatch.setattr(
        notification_module.smtplib,
        "SMTP_SSL",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("STARTTLS must not use SMTP_SSL")
        ),
    )
    hub = notification_module.NotificationHub(
        _config(
            wxwork={"enabled": False},
            dingtalk={"enabled": False},
            smtp={
                "enabled": True,
                "host": "smtp.internal",
                "port": 587,
                "username": "sender@example.com",
                "password": "",
                "to": "receiver@example.com",
                "security": "starttls",
                "auth_enabled": False,
                "timeout_sec": 2.5,
            },
        )
    )

    assert hub.channel_readiness()["smtp"] is True
    assert hub._send_smtp("test") is True
    assert calls[0] == ("connect", "smtp.internal", 587, 2.5)
    assert any(call[0] == "starttls" for call in calls)
    assert not any(call[0] == "login" for call in calls)
    assert any(call[0] == "sendmail" for call in calls)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("worker_count", 0),
        ("queue_maxsize", 0),
        ("enqueue_timeout_sec", -0.1),
        ("shutdown_timeout_sec", 0),
        ("cooldown_min", -1),
        ("timeout_sec", 0),
    ],
)
def test_notification_hub_rejects_invalid_dispatch_config(key, value):
    with pytest.raises(ValueError, match=f"notification.{key}"):
        notification_module.NotificationHub(
            _config(
                **{key: value},
                wxwork={"enabled": False},
                dingtalk={"enabled": False},
                smtp={"enabled": False},
            )
        )


def test_notification_hub_uses_bounded_queue_and_rolls_back_rejected_throttle(
    monkeypatch,
):
    hub = notification_module.NotificationHub(
        _config(
            worker_count=1,
            queue_maxsize=1,
            enqueue_timeout_sec=0.0,
            shutdown_timeout_sec=1.0,
            cooldown_min=5.0,
            wxwork={"enabled": True, "webhook_url": "https://wx.example"},
            dingtalk={"enabled": False},
            smtp={"enabled": False},
        )
    )
    started = threading.Event()
    release = threading.Event()
    callbacks = []

    def slow_send(_msg, channels=None):
        started.set()
        release.wait(2.0)
        result = notification_module.NotificationDeliveryResults()
        result["wxwork"] = True
        return result

    monkeypatch.setattr(hub, "_send_all", slow_send)
    try:
        assert hub.send(rule_id="first", on_complete=callbacks.append)
        assert started.wait(1.0)
        assert hub.send(rule_id="queued", on_complete=callbacks.append)
        assert hub.send(rule_id="retryable", on_complete=callbacks.append) is False
        stats = hub.get_delivery_stats()
        assert stats["pending_tasks"] == 2
        assert stats["rejected_tasks"] == 1

        release.set()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and len(callbacks) < 2:
            time.sleep(0.01)
        assert len(callbacks) == 2

        # Queue rejection must not consume this rule's cooldown reservation.
        assert hub.send(rule_id="retryable", on_complete=callbacks.append) is True
        assert hub.close() is True
        assert len(callbacks) == 3
        assert hub.send(rule_id="closed") is False
    finally:
        release.set()
        hub.close()


def test_notification_hub_unexpected_channel_exception_completes_failure_callback(
    monkeypatch,
):
    hub = notification_module.NotificationHub(
        _config(
            worker_count=1,
            queue_maxsize=2,
            wxwork={"enabled": True, "webhook_url": "https://wx.example"},
            dingtalk={"enabled": False},
            smtp={"enabled": False},
        )
    )
    completed = threading.Event()
    received = []
    monkeypatch.setattr(
        hub,
        "_send_wxwork",
        lambda _msg: (_ for _ in ()).throw(RuntimeError("sender exploded")),
    )

    try:
        assert hub.send(
            rule_id="exception",
            on_complete=lambda results: (received.append(results), completed.set()),
        )
        assert completed.wait(2.0)
        assert received[0] == {"wxwork": False}
        assert "sender exploded" in received[0].error
        stats = hub.get_delivery_stats()
        assert stats["failed_tasks"] == 1
        assert stats["pending_tasks"] == 0
    finally:
        assert hub.close()


def test_notification_hub_sends_ready_channels_in_parallel(monkeypatch):
    hub = notification_module.NotificationHub(
        _config(
            wxwork={"enabled": True, "webhook_url": "https://wx.example"},
            dingtalk={"enabled": True, "webhook_url": "https://dd.example"},
            smtp={"enabled": False},
        )
    )
    rendezvous = threading.Barrier(2)

    def _send(_msg):
        rendezvous.wait(timeout=1.0)
        return True

    monkeypatch.setattr(hub, "_send_wxwork", _send)
    monkeypatch.setattr(hub, "_send_dingtalk", _send)
    try:
        results = hub._send_all("parallel", ("wxwork", "dingtalk"))
        assert results == {"wxwork": True, "dingtalk": True}
        assert set(results.channel_latency_ms) == {"wxwork", "dingtalk"}
    finally:
        assert hub.close()


def test_notification_hub_records_false_channel_error_and_renders_unknown_field(
    monkeypatch,
):
    hub = notification_module.NotificationHub(
        _config(
            template="{rule_name} / {site_name}",
            wxwork={"enabled": True, "webhook_url": "https://wx.example"},
            dingtalk={"enabled": False},
            smtp={"enabled": False},
        )
    )
    monkeypatch.setattr(hub, "_send_wxwork", lambda _msg: False)
    try:
        assert notification_module._render(hub.template, rule_name="告警") == "告警 / -"
        results = hub._send_all("failure", ("wxwork",))
        assert results == {"wxwork": False}
        assert results.error == "wxwork: delivery rejected or failed"
    finally:
        assert hub.close()


def test_notification_hub_shutdown_instance_does_not_create_and_releases_singleton():
    assert notification_module.NotificationHub.shutdown_instance() is True
    assert notification_module.NotificationHub.existing_instance() is None
    hub = notification_module.NotificationHub.instance(
        _config(
            wxwork={"enabled": False},
            dingtalk={"enabled": False},
            smtp={"enabled": False},
        )
    )

    assert notification_module.NotificationHub.existing_instance() is hub
    assert notification_module.NotificationHub.shutdown_instance() is True
    assert notification_module.NotificationHub.existing_instance() is None


def test_notification_hub_close_reports_active_timeout_then_finishes(monkeypatch):
    hub = notification_module.NotificationHub(
        _config(
            worker_count=1,
            queue_maxsize=1,
            shutdown_timeout_sec=0.02,
            wxwork={"enabled": True, "webhook_url": "https://wx.example"},
            dingtalk={"enabled": False},
            smtp={"enabled": False},
        )
    )
    started = threading.Event()
    release = threading.Event()

    def blocked_send(_msg, channels=None):
        started.set()
        release.wait(2.0)
        result = notification_module.NotificationDeliveryResults()
        result["wxwork"] = True
        return result

    monkeypatch.setattr(hub, "_send_all", blocked_send)
    assert hub.send(rule_id="blocked")
    assert started.wait(1.0)
    assert hub.close() is False
    assert hub.get_delivery_stats()["active_tasks"] == 1
    release.set()
    assert hub.close() is True
    assert hub.get_delivery_stats()["live_workers"] == 0


def test_notification_hub_empty_template_falls_back_and_smtp_splits_recipients(
    monkeypatch,
):
    recipients = []

    class _SmtpClient:
        def __init__(self, *_args, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def sendmail(self, _sender, values, _message):
            recipients.extend(values)

    monkeypatch.setattr(notification_module.smtplib, "SMTP", _SmtpClient)
    hub = notification_module.NotificationHub(
        _config(
            template="",
            wxwork={"enabled": False},
            dingtalk={"enabled": False},
            smtp={
                "enabled": True,
                "host": "smtp.internal",
                "port": 25,
                "username": "sender@example.com",
                "password": "",
                "to": "first@example.com, second@example.com;third@example.com",
                "security": "plain",
                "auth_enabled": False,
            },
        )
    )
    try:
        assert "{rule_name}" in hub.template
        assert hub._send_smtp("test") is True
        assert recipients == [
            "first@example.com",
            "second@example.com",
            "third@example.com",
        ]
    finally:
        assert hub.close()
