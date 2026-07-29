from __future__ import annotations

import pytest

from yolov8.utils.api.web_mirror_config import WebMirrorSettings


def _config(**overrides):
    values = {
        "host": "127.0.0.1",
        "port": 0,
        "jpeg_quality": 82,
        "max_fps": 30.0,
        "max_clients": 4,
        "max_frame_bytes": 1048576,
        "control_message_max_bytes": 2048,
        "startup_timeout_sec": 2.0,
        "shutdown_timeout_sec": 2.0,
        "broadcast_timeout_sec": 0.5,
        "websocket_heartbeat_sec": 10.0,
        "reconnect_delay_ms": 500,
        "health_poll_interval_ms": 1000,
        "allowed_control_actions": ["pause", "resume", "snapshot"],
        "auth_token_env": "TEST_WEB_MIRROR_TOKEN",
        "require_token_for_remote": True,
        "access_log": False,
    }
    values.update(overrides)
    return {"web_mirror": values}


def test_settings_parse_config_and_browser_values(monkeypatch) -> None:
    monkeypatch.setenv("TEST_WEB_MIRROR_TOKEN", "secret")

    settings = WebMirrorSettings.from_config(
        _config(allowed_control_actions=" pause, resume, pause "),
        host="localhost",
        port=1234,
    )

    assert settings.host == "localhost"
    assert settings.port == 1234
    assert settings.allowed_control_actions == ("pause", "resume")
    assert settings.auth_token == "secret"
    assert settings.requires_authentication is True
    assert settings.is_loopback is True
    assert settings.browser_config() == {
        "reconnectDelayMs": 500,
        "healthPollIntervalMs": 1000,
    }
    assert "secret" not in repr(settings)
    assert "secret" not in str(settings.browser_config())


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "mirror.local", "192.168.1.10"])
def test_remote_bind_requires_environment_token(monkeypatch, host: str) -> None:
    monkeypatch.delenv("TEST_WEB_MIRROR_TOKEN", raising=False)

    with pytest.raises(ValueError, match="requires a token"):
        WebMirrorSettings.from_config(_config(host=host))


def test_remote_bind_accepts_environment_token(monkeypatch) -> None:
    monkeypatch.setenv("TEST_WEB_MIRROR_TOKEN", "remote-secret")

    settings = WebMirrorSettings.from_config(_config(host="0.0.0.0"))

    assert settings.host == "0.0.0.0"
    assert settings.auth_token == "remote-secret"
    assert settings.is_loopback is False


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"host": ""}, "host"),
        ({"port": 65536}, "port"),
        ({"jpeg_quality": 0}, "jpeg_quality"),
        ({"max_fps": 0}, "max_fps"),
        ({"max_clients": 0}, "max_clients"),
        ({"max_frame_bytes": 0}, "max_frame_bytes"),
        ({"control_message_max_bytes": 0}, "control_message_max_bytes"),
        ({"startup_timeout_sec": 0}, "startup_timeout_sec"),
        ({"shutdown_timeout_sec": 0}, "shutdown_timeout_sec"),
        ({"broadcast_timeout_sec": 0}, "broadcast_timeout_sec"),
        ({"websocket_heartbeat_sec": 0}, "websocket_heartbeat_sec"),
        ({"reconnect_delay_ms": 0}, "polling intervals"),
        ({"health_poll_interval_ms": 0}, "polling intervals"),
        ({"allowed_control_actions": []}, "allowed_control_actions"),
    ],
)
def test_invalid_settings_are_rejected(monkeypatch, override, message: str) -> None:
    monkeypatch.delenv("TEST_WEB_MIRROR_TOKEN", raising=False)

    with pytest.raises((TypeError, ValueError), match=message):
        WebMirrorSettings.from_config(_config(**override))


def test_control_actions_reject_unsupported_value_type() -> None:
    with pytest.raises(TypeError, match="allowed_control_actions"):
        WebMirrorSettings.from_config(_config(allowed_control_actions=object()))
