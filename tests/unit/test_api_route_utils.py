import logging
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from yolov8.api.route_utils import (
    build_error_responses,
    log_and_raise_http_error,
    require_permission,
    success_response,
)


class FakeApiMiddleware:
    def __init__(self, *, auth_enabled=True, allowed=True):
        self.auth_enabled = auth_enabled
        self._allowed = allowed

    def check_permission(self, auth_info, permission):
        return self._allowed and auth_info == {"role": permission}


def _deps(api_middleware):
    return SimpleNamespace(get_api_middleware=lambda: api_middleware)


def test_success_response_wraps_payload():
    payload = success_response(message="ok", count=2)
    assert payload == {"success": True, "message": "ok", "count": 2}


def test_build_error_responses_uses_standard_error_model():
    responses = build_error_responses(400, 422, 500)

    assert sorted(responses) == [400, 422, 500]
    assert responses[422]["description"] == "Validation Error"
    assert responses[500]["model"].__name__ == "ApiErrorResponse"


def test_require_permission_skips_when_auth_disabled():
    require_permission(_deps(FakeApiMiddleware(auth_enabled=False)), None, "detect")


def test_require_permission_accepts_allowed_request():
    request = SimpleNamespace(state=SimpleNamespace(auth_info={"role": "detect"}))
    require_permission(_deps(FakeApiMiddleware(auth_enabled=True, allowed=True)), request, "detect")


def test_require_permission_raises_on_missing_permission():
    request = SimpleNamespace(state=SimpleNamespace(auth_info={"role": "viewer"}))
    with pytest.raises(HTTPException) as exc_info:
        require_permission(_deps(FakeApiMiddleware(auth_enabled=True, allowed=False)), request, "detect")

    assert exc_info.value.status_code == 403


def test_require_permission_allows_missing_request_when_opted_in():
    require_permission(
        _deps(FakeApiMiddleware(auth_enabled=True, allowed=False)),
        None,
        "admin",
        allow_missing_request=True,
    )


def test_log_and_raise_http_error_raises_http_exception():
    with pytest.raises(HTTPException) as exc_info:
        log_and_raise_http_error(logging.getLogger("test-api-utils"), "boom", ValueError("bad"))

    assert exc_info.value.status_code == 500
    assert exc_info.value.detail == "bad"
