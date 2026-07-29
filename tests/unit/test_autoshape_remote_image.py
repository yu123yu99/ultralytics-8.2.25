from __future__ import annotations

from io import BytesIO

import pytest
from PIL import Image

from yolov8.models.yolov5 import autoshape


class _Response:
    def __init__(self, payload: bytes) -> None:
        self.raw = BytesIO(payload)
        self.closed = False
        self.status_checked = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.closed = True
        self.raw.close()

    def raise_for_status(self) -> None:
        self.status_checked = True


def _png_payload() -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (3, 2), color=(10, 20, 30)).save(buffer, format="PNG")
    return buffer.getvalue()


def test_remote_image_loader_uses_configured_timeout_and_closes_response(monkeypatch):
    response = _Response(_png_payload())
    request_args = {}

    class _Config:
        def get(self, key):
            assert key == "prediction.remote_image_timeout_sec"
            return 7.5

    monkeypatch.setattr("yolov8.core.setup.get_config", lambda: _Config())

    def fake_get(url, **kwargs):
        request_args.update({"url": url, **kwargs})
        return response

    monkeypatch.setattr(autoshape.requests, "get", fake_get)

    image = autoshape._load_image_source("https://example.invalid/image.png")

    assert image.size == (3, 2)
    assert request_args == {
        "url": "https://example.invalid/image.png",
        "stream": True,
        "timeout": 7.5,
    }
    assert response.status_checked is True
    assert response.closed is True


def test_local_image_loader_releases_source_file(tmp_path):
    source = tmp_path / "image.png"
    Image.new("RGB", (4, 3)).save(source)

    image = autoshape._load_image_source(source)
    source.unlink()

    assert image.size == (4, 3)


@pytest.mark.parametrize("value", [None, True, 0, -1, float("inf"), float("nan")])
def test_remote_image_timeout_rejects_invalid_values(monkeypatch, value):
    class _Config:
        def get(self, key):
            return value

    monkeypatch.setattr("yolov8.core.setup.get_config", lambda: _Config())

    with pytest.raises(ValueError, match="remote_image_timeout_sec"):
        autoshape._remote_image_timeout_sec()
