from __future__ import annotations

import hashlib
import io

import pytest

from yolov8.plugins import PluginNotAvailable
from yolov8.plugins import gesture_backends


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()


def test_gesture_model_asset_downloads_atomically_and_reuses_valid_file(tmp_path, monkeypatch):
    payload = b"verified-mediapipe-model"
    expected = hashlib.sha256(payload).hexdigest()
    model_path = tmp_path / "hand_landmarker.task"
    calls = []

    def open_model(url, timeout):
        calls.append((url, timeout))
        return _Response(payload)

    monkeypatch.setattr(gesture_backends, "urlopen", open_model)
    gesture_backends._ensure_model_asset(
        path=model_path,
        url="https://example.test/hand_landmarker.task",
        expected_sha256=expected,
        auto_download=True,
        timeout_sec=15.0,
        chunk_bytes=4,
    )
    gesture_backends._ensure_model_asset(
        path=model_path,
        url="https://example.test/hand_landmarker.task",
        expected_sha256=expected,
        auto_download=True,
        timeout_sec=15.0,
        chunk_bytes=4,
    )

    assert model_path.read_bytes() == payload
    assert calls == [("https://example.test/hand_landmarker.task", 15.0)]
    assert not model_path.with_suffix(".task.download").exists()


def test_gesture_model_asset_rejects_bad_checksum_without_replacing_file(tmp_path, monkeypatch):
    model_path = tmp_path / "hand_landmarker.task"
    model_path.write_bytes(b"existing-invalid-file")
    monkeypatch.setattr(gesture_backends, "urlopen", lambda *_args, **_kwargs: _Response(b"bad"))

    with pytest.raises(PluginNotAvailable, match="校验失败"):
        gesture_backends._ensure_model_asset(
            path=model_path,
            url="https://example.test/hand_landmarker.task",
            expected_sha256=hashlib.sha256(b"expected").hexdigest(),
            auto_download=True,
            timeout_sec=15.0,
            chunk_bytes=4,
        )

    assert model_path.read_bytes() == b"existing-invalid-file"
    assert not model_path.with_suffix(".task.download").exists()


def test_gesture_model_asset_requires_https(tmp_path):
    with pytest.raises(PluginNotAvailable, match="HTTPS"):
        gesture_backends._ensure_model_asset(
            path=tmp_path / "hand_landmarker.task",
            url="http://example.test/hand_landmarker.task",
            expected_sha256="abc",
            auto_download=True,
            timeout_sec=15.0,
            chunk_bytes=4,
        )
