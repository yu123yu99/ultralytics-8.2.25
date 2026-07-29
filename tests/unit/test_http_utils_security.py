import io
import urllib.request

import pytest

from yolov8.utils.common.http_utils import (
    build_http_request,
    open_http_url,
    validate_http_url,
)


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "ftp://example.test/file",
        "https:///missing-host",
        "https://user:secret@example.test/path",
        " https://example.test/path",
        "https://example.test/path\r\nX-Test: injected",
        "https://example.test:70000/path",
    ],
)
def test_validate_http_url_rejects_unsafe_or_malformed_urls(url):
    with pytest.raises(ValueError):
        validate_http_url(url)


def test_validate_http_url_can_require_https():
    with pytest.raises(ValueError, match="https"):
        validate_http_url("http://example.test/model", allowed_schemes={"https"})

    assert (
        validate_http_url(
            "https://example.test/model",
            allowed_schemes={"https"},
        )
        == "https://example.test/model"
    )


def test_build_http_request_preserves_valid_payload_and_headers():
    request = build_http_request(
        "https://example.test/hook",
        data=b"{}",
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    assert request.full_url == "https://example.test/hook"
    assert request.data == b"{}"
    assert request.get_method() == "POST"


def test_open_http_url_validates_before_calling_urlopen(monkeypatch):
    calls = []
    response = io.BytesIO(b"ok")
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda value, timeout=None: calls.append((value, timeout)) or response,
    )

    assert open_http_url("https://example.test", timeout=2.5) is response
    assert calls == [("https://example.test", 2.5)]

    with pytest.raises(ValueError):
        open_http_url("file:///etc/passwd")
    assert len(calls) == 1
