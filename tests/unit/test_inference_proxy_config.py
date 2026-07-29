import sys
import types

import numpy as np
import pytest

from yolov8.deployment.inference_proxy import InferenceProxy


class _Config:
    def __init__(self, values):
        self._values = values

    def get(self, key, default=None):
        return self._values.get(key, default)


class _FakeResponse:
    status_code = 200

    def json(self):
        return {"ok": True}


def test_inference_proxy_reads_url_timeout_and_redirect_levels_from_config():
    cfg = _Config(
        {
            "api.inference_proxy.url": "http://remote.example/infer",
            "api.inference_proxy.timeout_sec": "3.5",
            "api.inference_proxy.redirect_levels": ["critical"],
        }
    )

    proxy = InferenceProxy(config_manager=cfg)

    assert proxy.remote_url == "http://remote.example/infer"
    assert proxy.timeout_sec == 3.5
    assert proxy.should_redirect("critical") is True
    assert proxy.should_redirect("warning") is False


def test_inference_proxy_explicit_args_override_config():
    cfg = _Config(
        {
            "api.inference_proxy.url": "http://config.example/infer",
            "api.inference_proxy.timeout_sec": 2.0,
            "api.inference_proxy.redirect_levels": ["warning"],
        }
    )

    proxy = InferenceProxy(
        remote_url="http://override.example/infer",
        timeout_sec=1.25,
        redirect_levels=["manual"],
        config_manager=cfg,
    )

    assert proxy.remote_url == "http://override.example/infer"
    assert proxy.timeout_sec == 1.25
    assert proxy.should_redirect("manual") is True
    assert proxy.should_redirect("warning") is False


def test_forward_request_uses_configured_timeout(monkeypatch):
    calls = {}

    fake_cv2 = types.SimpleNamespace(
        IMWRITE_JPEG_QUALITY=1,
        imencode=lambda *args: (True, np.array([1, 2, 3], dtype=np.uint8)),
    )
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    def fake_post(
        url,
        *,
        data,
        files,
        timeout,
        allow_redirects,
        stream,
    ):
        calls["url"] = url
        calls["data"] = data
        calls["files"] = files
        calls["timeout"] = timeout
        calls["allow_redirects"] = allow_redirects
        calls["stream"] = stream
        return _FakeResponse()

    monkeypatch.setattr("yolov8.deployment.inference_proxy.requests.post", fake_post)
    cfg = _Config(
        {
            "api.inference_proxy.url": "http://remote.example/infer",
            "api.inference_proxy.timeout_sec": 4.0,
            "api.inference_proxy.redirect_levels": ["critical", "warning"],
        }
    )
    proxy = InferenceProxy(config_manager=cfg)

    result = proxy.forward_request(
        np.zeros((1, 1, 3), dtype=np.uint8), {"source": "unit"}
    )

    assert result == {"ok": True}
    assert calls["url"] == "http://remote.example/infer"
    assert calls["timeout"] == 4.0
    assert calls["allow_redirects"] is False
    assert calls["stream"] is True
    assert calls["data"]["metadata"] == '{"source":"unit"}'
    assert calls["files"]["image"] == (
        "frame.jpg",
        b"\x01\x02\x03",
        "image/jpeg",
    )


def test_inference_proxy_requires_complete_config():
    with pytest.raises(ValueError, match="Missing inference proxy configuration"):
        InferenceProxy(config_manager=_Config({}))
