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
    starts = []

    class _Thread:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def start(self):
            starts.append(self.kwargs)

    monkeypatch.setattr(notification_module.threading, "Thread", _Thread)
    hub = notification_module.NotificationHub(
        _config(
            cooldown_min=5.0,
            wxwork={"enabled": True, "webhook_url": "https://wx.example"},
            dingtalk={"enabled": False},
            smtp={"enabled": False},
        )
    )

    assert hub.send(rule_id="guard_1", rule_name="test") is True
    assert hub.send(rule_id="guard_1", rule_name="test") is False
    assert hub.send(rule_id="guard_1", force=True, rule_name="test") is True
    assert len(starts) == 2


def test_notification_hub_can_throttle_same_rule_per_camera(monkeypatch):
    starts = []

    class _Thread:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def start(self):
            starts.append(self.kwargs)

    monkeypatch.setattr(notification_module.threading, "Thread", _Thread)
    hub = notification_module.NotificationHub(
        _config(
            cooldown_min=5.0,
            wxwork={"enabled": True, "webhook_url": "https://wx.example"},
            dingtalk={"enabled": False},
            smtp={"enabled": False},
        )
    )

    assert hub.send(rule_id="guard", throttle_key="guard:camera:0") is True
    assert hub.send(rule_id="guard", throttle_key="guard:camera:1") is True
    assert hub.send(rule_id="guard", throttle_key="guard:camera:0") is False
    assert len(starts) == 2


def test_notification_hub_rejects_send_without_ready_channel(monkeypatch):
    monkeypatch.setattr(
        notification_module.threading,
        "Thread",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("must not start")),
    )
    hub = notification_module.NotificationHub(
        _config(
            wxwork={"enabled": True, "webhook_url": ""},
            dingtalk={"enabled": False},
            smtp={"enabled": False},
        )
    )

    assert hub.send(rule_id="guard_1", rule_name="test") is False


def test_notification_hub_reports_results_for_selected_channels(monkeypatch):
    class _ImmediateThread:
        def __init__(self, *, target, args, **_kwargs):
            self._target = target
            self._args = args

        def start(self):
            self._target(*self._args)

    monkeypatch.setattr(notification_module.threading, "Thread", _ImmediateThread)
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
