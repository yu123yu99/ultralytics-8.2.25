from concurrent.futures import ThreadPoolExecutor
from datetime import timezone
from types import SimpleNamespace

import pytest

from yolov8.utils.api import api_auth as module


def _authenticator() -> module.APIAuthenticator:
    config = SimpleNamespace(
        get=lambda key, default=None: {
            "api.jwt_expiration_sec": 120,
            "api.session_expiration_sec": 240,
        }.get(key, default)
    )
    return module.APIAuthenticator(
        secret_key="test-secret",
        config_manager=config,
    )


def test_jwt_payload_uses_timezone_aware_utc_datetimes(monkeypatch):
    captured = {}

    class FakeJWT:
        @staticmethod
        def encode(payload, secret_key, algorithm):
            captured.update(
                payload=payload,
                secret_key=secret_key,
                algorithm=algorithm,
            )
            return "token"

    monkeypatch.setattr(module, "JWT_AVAILABLE", True)
    monkeypatch.setattr(module, "jwt", FakeJWT, raising=False)
    config = SimpleNamespace(get=lambda key, default=None: default)
    authenticator = module.APIAuthenticator(
        secret_key="test-secret",
        jwt_expiration_sec=120,
        session_expiration_sec=240,
        config_manager=config,
    )

    assert authenticator.create_jwt_token("user-1", ["read"]) == "token"
    assert captured["payload"]["iat"].tzinfo is timezone.utc
    assert captured["payload"]["exp"].tzinfo is timezone.utc
    assert captured["payload"]["exp"] > captured["payload"]["iat"]


def test_real_pyjwt_round_trip_and_configured_session_duration(monkeypatch):
    now = 1_000.0
    config = SimpleNamespace(
        get=lambda key, default=None: {
            "api.jwt_expiration_sec": 120,
            "api.session_expiration_sec": 240,
        }.get(key, default)
    )
    authenticator = module.APIAuthenticator(
        secret_key="test-secret",
        config_manager=config,
    )

    token = authenticator.create_jwt_token("user-1", ["read"])
    assert authenticator.verify_jwt_token(token)["user_id"] == "user-1"

    monkeypatch.setattr(module.time, "time", lambda: now)
    session_id = authenticator.create_session("user-2", ["write"])
    assert authenticator.sessions[session_id]["expires_at"] == now + 240


@pytest.mark.parametrize(
    ("key_id", "permissions", "expires_in"),
    [
        ("", ["read"], None),
        ("key", [], None),
        ("key", ["read", ""], None),
        ("key", ["read"], 0),
        ("key", ["read"], True),
    ],
)
def test_create_api_key_rejects_invalid_direct_inputs(
    key_id,
    permissions,
    expires_in,
):
    authenticator = _authenticator()

    with pytest.raises(ValueError):
        authenticator.create_api_key(key_id, permissions, expires_in)

    assert authenticator.api_keys == {}


def test_create_api_key_rejects_duplicate_without_replacing_original():
    authenticator = _authenticator()
    api_key = authenticator.create_api_key("ops", ["read"])
    original = authenticator.api_keys["ops"]

    with pytest.raises(module.APIKeyExistsError):
        authenticator.create_api_key("ops", ["admin"])

    assert authenticator.api_keys["ops"] is original
    assert authenticator.verify_api_key(api_key) == "ops"
    assert authenticator.authenticate({"api_key": api_key}) == {
        "user_id": "ops",
        "permissions": ["read"],
    }


def test_register_api_key_uses_supplied_secret_without_logging_it(caplog):
    authenticator = _authenticator()
    supplied_key = "configured-secret-material-0123456789"

    with caplog.at_level("INFO"):
        authenticator.register_api_key(
            "ops",
            supplied_key,
            ["read", "read"],
        )

    assert authenticator.verify_api_key(supplied_key) == "ops"
    assert authenticator.api_keys["ops"].permissions == ["read"]
    assert supplied_key not in caplog.text


@pytest.mark.parametrize("api_key", ["", "   ", " secret", "secret "])
def test_register_api_key_rejects_unusable_secret_material(api_key):
    authenticator = _authenticator()

    with pytest.raises(ValueError, match="api_key"):
        authenticator.register_api_key("ops", api_key, ["read"])

    assert authenticator.api_keys == {}


def test_verify_api_key_uses_constant_time_digest_comparison(monkeypatch):
    authenticator = _authenticator()
    api_key = authenticator.create_api_key("ops", ["read"])
    original_compare = module.hmac.compare_digest
    compared = []

    def tracked_compare(left, right):
        compared.append((left, right))
        return original_compare(left, right)

    monkeypatch.setattr(module.hmac, "compare_digest", tracked_compare)

    assert authenticator.verify_api_key(api_key) == "ops"
    assert compared


def test_api_key_verification_statistics_are_thread_safe():
    authenticator = _authenticator()
    api_key = authenticator.create_api_key("ops", ["read"])
    attempts = 500

    with ThreadPoolExecutor(max_workers=16) as executor:
        results = list(
            executor.map(
                authenticator.verify_api_key,
                [api_key] * attempts,
            )
        )

    assert results == ["ops"] * attempts
    assert authenticator.get_statistics() == {
        "total_auth_attempts": attempts,
        "successful_auths": attempts,
        "failed_auths": 0,
        "auth_method": "api_key",
        "api_keys_count": 1,
        "sessions_count": 0,
    }


def test_verify_session_returns_an_isolated_permissions_copy():
    authenticator = _authenticator()
    session_id = authenticator.create_session("user-1", ["read"])

    verified = authenticator.verify_session(session_id)
    verified["permissions"].append("admin")

    assert authenticator.verify_session(session_id)["permissions"] == ["read"]
