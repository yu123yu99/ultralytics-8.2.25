from __future__ import annotations

import hashlib
import io
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from yolov8.plugins import PluginNotAvailable
from yolov8.plugins import gesture_backends
from yolov8.utils.common.filesystem_retry import FilesystemRetrySettings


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
    assert not list(tmp_path.glob(".*.download"))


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
    assert not list(tmp_path.glob(".*.download"))


def test_gesture_model_asset_requires_https(tmp_path):
    with pytest.raises(PluginNotAvailable, match="HTTPS"):
        gesture_backends._ensure_model_asset(
            path=tmp_path / "hand_landmarker.task",
            url="http://example.test/hand_landmarker.task",
            expected_sha256=hashlib.sha256(b"model").hexdigest(),
            auto_download=True,
            timeout_sec=15.0,
            chunk_bytes=4,
        )


def test_gesture_model_publish_retries_transient_conflict(
    tmp_path,
    monkeypatch,
) -> None:
    payload = b"verified-mediapipe-model"
    model_path = tmp_path / "hand_landmarker.task"
    real_replace = gesture_backends.os.replace
    attempts = 0

    def transient_replace(source, destination):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise PermissionError("simulated sharing conflict")
        return real_replace(source, destination)

    monkeypatch.setattr(
        gesture_backends,
        "urlopen",
        lambda *_args, **_kwargs: _Response(payload),
    )
    monkeypatch.setattr(gesture_backends.os, "replace", transient_replace)

    gesture_backends._ensure_model_asset(
        path=model_path,
        url="https://example.test/hand_landmarker.task",
        expected_sha256=hashlib.sha256(payload).hexdigest(),
        auto_download=True,
        timeout_sec=15.0,
        chunk_bytes=4,
        filesystem_retry_settings=FilesystemRetrySettings(2, 0),
    )

    assert attempts == 2
    assert model_path.read_bytes() == payload
    assert not list(tmp_path.glob(".*.download"))


def test_gesture_model_directory_creation_retries_transient_conflict(
    tmp_path,
    monkeypatch,
) -> None:
    payload = b"verified-mediapipe-model"
    model_dir = tmp_path / "models"
    model_path = model_dir / "hand_landmarker.task"
    real_mkdir = type(model_dir).mkdir
    attempts = 0

    def transient_mkdir(self, *args, **kwargs):
        nonlocal attempts
        if self == model_dir:
            attempts += 1
            if attempts == 1:
                raise PermissionError("simulated directory conflict")
        return real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(gesture_backends.Path, "mkdir", transient_mkdir)
    monkeypatch.setattr(
        gesture_backends,
        "urlopen",
        lambda *_args, **_kwargs: _Response(payload),
    )

    gesture_backends._ensure_model_asset(
        path=model_path,
        url="https://example.test/hand_landmarker.task",
        expected_sha256=hashlib.sha256(payload).hexdigest(),
        auto_download=True,
        timeout_sec=15.0,
        chunk_bytes=4,
        filesystem_retry_settings=FilesystemRetrySettings(2, 0),
    )

    assert attempts == 2
    assert model_path.read_bytes() == payload
    assert not list(model_dir.glob(".*.download"))


def test_gesture_model_read_failure_is_wrapped_after_retries(
    tmp_path,
    monkeypatch,
) -> None:
    model_path = tmp_path / "hand_landmarker.task"
    model_path.write_bytes(b"existing-model")
    attempts = 0

    def unreadable_model(*_args, **_kwargs):
        nonlocal attempts
        attempts += 1
        raise PermissionError("simulated read conflict")

    monkeypatch.setattr(gesture_backends, "_file_sha256", unreadable_model)

    with pytest.raises(PluginNotAvailable, match="读取失败"):
        gesture_backends._ensure_model_asset(
            path=model_path,
            url="https://example.test/hand_landmarker.task",
            expected_sha256=hashlib.sha256(b"expected").hexdigest(),
            auto_download=True,
            timeout_sec=15.0,
            chunk_bytes=4,
            filesystem_retry_settings=FilesystemRetrySettings(2, 0),
        )

    assert attempts == 2


def test_concurrent_gesture_downloads_use_unique_staging_files(
    tmp_path,
    monkeypatch,
) -> None:
    payload = b"verified-mediapipe-model"
    expected = hashlib.sha256(payload).hexdigest()
    model_path = tmp_path / "hand_landmarker.task"
    workers = 4
    barrier = threading.Barrier(workers)

    def synchronized_open(*_args, **_kwargs):
        barrier.wait(timeout=5)
        return _Response(payload)

    monkeypatch.setattr(gesture_backends, "urlopen", synchronized_open)

    def download(_index):
        gesture_backends._ensure_model_asset(
            path=model_path,
            url="https://example.test/hand_landmarker.task",
            expected_sha256=expected,
            auto_download=True,
            timeout_sec=15.0,
            chunk_bytes=4,
            filesystem_retry_settings=FilesystemRetrySettings(5, 0.01),
        )

    with ThreadPoolExecutor(max_workers=workers) as executor:
        list(executor.map(download, range(workers)))

    assert model_path.read_bytes() == payload
    assert not list(tmp_path.glob(".*.download"))
