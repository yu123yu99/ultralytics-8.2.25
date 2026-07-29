from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from yolov8.deployment import inference_proxy as module
from yolov8.deployment.inference_proxy import InferenceProxy
from yolov8.deployment.inference_proxy_config import (
    load_inference_proxy_limits,
)


class DictConfig:
    def __init__(self, values=None) -> None:
        self.values = values or {}

    def get(self, key, default=None):
        return self.values.get(key, default)


def _config(**overrides) -> DictConfig:
    values = {
        "api.inference_proxy.url": "https://edge.example/infer",
        "api.inference_proxy.timeout_sec": 2.0,
        "api.inference_proxy.redirect_levels": ["critical", "warning"],
        "api.inference_proxy.allowed_hosts": ["edge.example"],
        "api.inference_proxy.max_frame_pixels": 1024,
        "api.inference_proxy.max_encoded_image_bytes": 1024,
        "api.inference_proxy.max_metadata_bytes": 1024,
        "api.inference_proxy.max_response_bytes": 1024,
        "api.inference_proxy.response_chunk_bytes": 64,
        "api.inference_proxy.jpeg_quality": 90,
    }
    values.update(overrides)
    return DictConfig(values)


@pytest.mark.parametrize(
    "url",
    [
        "http://user:password@edge.example/infer",
        "https://edge.example/infer#fragment",
        "http://169.254.169.254/latest/meta-data",
        "http://0.0.0.0/infer",
        "http://224.0.0.1/infer",
        "http://edge.example:99999/infer",
    ],
)
def test_proxy_rejects_unsafe_or_malformed_endpoints(url) -> None:
    with pytest.raises(ValueError):
        InferenceProxy(remote_url=url, config_manager=_config())


def test_proxy_enforces_configured_host_allowlist() -> None:
    with pytest.raises(ValueError, match="not allowed"):
        InferenceProxy(
            config_manager=_config(
                **{"api.inference_proxy.allowed_hosts": ["other.example"]}
            )
        )


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("api.inference_proxy.max_frame_pixels", 0),
        ("api.inference_proxy.max_encoded_image_bytes", True),
        ("api.inference_proxy.max_metadata_bytes", 1.5),
        ("api.inference_proxy.max_response_bytes", float("nan")),
        ("api.inference_proxy.response_chunk_bytes", "bad"),
        ("api.inference_proxy.jpeg_quality", 101),
        ("api.inference_proxy.allowed_hosts", []),
        ("api.inference_proxy.allowed_hosts", [123]),
    ],
)
def test_proxy_resource_config_is_strict(key, value) -> None:
    with pytest.raises(ValueError):
        load_inference_proxy_limits(
            _config(**{key: value}),
            remote_hostname="edge.example",
        )


class StreamingResponse:
    status_code = 200

    def __init__(self, document, *, content_length=None) -> None:
        self.payload = json.dumps(document).encode("utf-8")
        self.headers = {}
        if content_length is not None:
            self.headers["Content-Length"] = str(content_length)
        self.closed = False

    def iter_content(self, chunk_size):
        assert chunk_size > 0
        midpoint = max(1, len(self.payload) // 2)
        yield self.payload[:midpoint]
        yield self.payload[midpoint:]

    def close(self) -> None:
        self.closed = True


def test_forward_uses_bounded_non_redirecting_stream_protocol(
    monkeypatch,
) -> None:
    calls = {}
    response = StreamingResponse({"detections": [1]})

    def fake_encode(extension, frame, parameters):
        assert extension == ".jpg"
        assert frame.shape == (4, 4, 3)
        assert parameters == [cv2.IMWRITE_JPEG_QUALITY, 90]
        return True, np.array([1, 2, 3], dtype=np.uint8)

    def fake_post(
        url,
        *,
        data,
        files,
        timeout,
        allow_redirects,
        stream,
    ):
        calls.update(
            {
                "url": url,
                "data": data,
                "files": files,
                "timeout": timeout,
                "allow_redirects": allow_redirects,
                "stream": stream,
            }
        )
        return response

    monkeypatch.setattr(cv2, "imencode", fake_encode)
    monkeypatch.setattr(module.requests, "post", fake_post)
    proxy = InferenceProxy(config_manager=_config())
    result = proxy.forward_request(
        np.zeros((4, 4, 3), dtype=np.uint8),
        {"risk": "critical", "score": 0.9},
    )

    assert result == {"detections": [1]}
    assert calls["url"] == "https://edge.example/infer"
    assert calls["timeout"] == 2.0
    assert calls["allow_redirects"] is False
    assert calls["stream"] is True
    assert json.loads(calls["data"]["metadata"]) == {
        "risk": "critical",
        "score": 0.9,
    }
    assert calls["files"]["image"] == (
        "frame.jpg",
        b"\x01\x02\x03",
        "image/jpeg",
    )
    assert response.closed is True


def test_redirect_response_is_not_followed_and_is_closed(monkeypatch) -> None:
    response = StreamingResponse({"redirect": True})
    response.status_code = 302
    calls = []
    monkeypatch.setattr(
        module.requests,
        "post",
        lambda *args, **kwargs: calls.append(kwargs) or response,
    )
    proxy = InferenceProxy(config_manager=_config())

    assert (
        proxy.forward_request(
            np.zeros((2, 2, 3), dtype=np.uint8),
            {},
        )
        is None
    )
    assert len(calls) == 1
    assert calls[0]["allow_redirects"] is False
    assert response.closed is True


@pytest.mark.parametrize(
    "response",
    [
        StreamingResponse({"ok": True}, content_length=2048),
        StreamingResponse({"large": "x" * 2048}),
        StreamingResponse(["not", "an", "object"]),
    ],
)
def test_response_size_and_schema_are_enforced(monkeypatch, response) -> None:
    monkeypatch.setattr(
        module.requests,
        "post",
        lambda *_args, **_kwargs: response,
    )
    proxy = InferenceProxy(config_manager=_config())

    assert (
        proxy.forward_request(
            np.zeros((2, 2, 3), dtype=np.uint8),
            {},
        )
        is None
    )
    assert response.closed is True


def test_request_frame_image_and_metadata_limits_prevent_network_calls(
    monkeypatch,
) -> None:
    calls = []
    monkeypatch.setattr(
        module.requests,
        "post",
        lambda *_args, **_kwargs: calls.append(True),
    )
    proxy = InferenceProxy(
        config_manager=_config(
            **{
                "api.inference_proxy.max_frame_pixels": 3,
                "api.inference_proxy.max_metadata_bytes": 8,
                "api.inference_proxy.max_encoded_image_bytes": 2,
            }
        )
    )

    assert proxy.forward_request(np.zeros((2, 2, 3)), {}) is None
    assert proxy.forward_request(np.zeros((1, 1, 3)), "bad") is None
    assert (
        proxy.forward_request(
            np.zeros((1, 1, 3)),
            {"metadata": "too-long"},
        )
        is None
    )
    assert proxy.forward_request(np.zeros((1, 1, 3)), {}) is None
    assert calls == []


def test_proxy_activation_and_request_time_endpoint_revalidation(
    monkeypatch,
) -> None:
    calls = []
    monkeypatch.setattr(
        module.requests,
        "post",
        lambda *_args, **_kwargs: calls.append(True),
    )
    proxy = InferenceProxy(config_manager=_config())

    proxy.set_active(False)
    assert proxy.should_redirect("critical") is False
    assert proxy.forward_request(np.zeros((1, 1, 3)), {}) is None
    with pytest.raises(TypeError, match="boolean"):
        proxy.set_active("false")
    with pytest.raises(TypeError, match="boolean"):
        proxy.is_active = 1

    proxy.set_active(True)
    proxy._remote_url = "http://169.254.169.254/latest/meta-data"
    assert proxy.forward_request(np.zeros((1, 1, 3)), {}) is None
    assert calls == []


def test_response_close_failure_does_not_discard_valid_result(
    monkeypatch,
) -> None:
    class CloseFailureResponse:
        status_code = 200
        headers = {}

        @staticmethod
        def json():
            return {"ok": True}

        @staticmethod
        def close():
            raise OSError("close failed")

    monkeypatch.setattr(
        module.requests,
        "post",
        lambda *_args, **_kwargs: CloseFailureResponse(),
    )
    proxy = InferenceProxy(config_manager=_config())
    assert proxy.forward_request(np.zeros((1, 1, 3)), {}) == {"ok": True}


def test_all_shipped_configs_define_proxy_resource_limits() -> None:
    root = Path(__file__).resolve().parents[2]
    expected = {
        "allowed_hosts": ["127.0.0.1", "localhost", "::1"],
        "max_frame_pixels": 16_777_216,
        "max_encoded_image_bytes": 10_485_760,
        "max_metadata_bytes": 262_144,
        "max_response_bytes": 4_194_304,
        "response_chunk_bytes": 65_536,
        "jpeg_quality": 90,
    }
    for relative in (
        "config.example.yaml",
        "config.yaml",
        "config.yaml.stable",
        "yolov8/config.yaml",
        "yolov8/config/default_config.yaml",
    ):
        payload = yaml.safe_load((root / relative).read_text(encoding="utf-8"))
        section = payload["api"]["inference_proxy"]
        assert {key: section[key] for key in expected} == expected
