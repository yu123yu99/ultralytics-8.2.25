from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from yolov8.data.anonymizer import DataAnonymizer
from yolov8.data.remote_sync import RemoteSyncCancelled, RemoteSyncEngine


class _Config:
    def __init__(self, values: dict) -> None:
        self.values = values

    def get(self, key, default=None):
        return self.values.get(key, default)


def test_remote_sync_mock_transfer_honors_cancellation(monkeypatch, tmp_path) -> None:
    monkeypatch.setitem(sys.modules, "paramiko", None)
    progress: list[tuple[int, int]] = []
    cancelled = False

    def on_progress(transferred: int, total: int) -> None:
        nonlocal cancelled
        progress.append((transferred, total))
        cancelled = True

    engine = RemoteSyncEngine(
        "edge-a",
        22,
        "operator",
        "secret",
        cfg=_Config(
            {
                "remote_sync.allow_mock_fallback": True,
                "remote_sync.mock_total_size_bytes": 5,
                "remote_sync.mock_chunk_size_bytes": 1,
                "remote_sync.mock_sleep_sec": 0,
            }
        ),
    )

    with pytest.raises(RemoteSyncCancelled):
        engine.pull_dataset(
            "/remote/data.zip",
            str(tmp_path / "downloads"),
            progress_callback=on_progress,
            should_cancel=lambda: cancelled,
        )

    assert progress == [(1, 5)]


def test_remote_sync_sftp_cancel_removes_partial_and_preserves_existing(
    monkeypatch,
    tmp_path,
) -> None:
    cancelled = False
    clients = []

    class FakeSFTP:
        closed = False

        @staticmethod
        def stat(_remote_path):
            return SimpleNamespace(st_size=4)

        @staticmethod
        def get(_remote_path, local_path, callback=None):
            Path(local_path).write_text("partial", encoding="utf-8")
            if callback:
                callback(1, 4)

        def close(self) -> None:
            self.closed = True

    class FakeSSHClient:
        def __init__(self) -> None:
            self.sftp = FakeSFTP()
            self.closed = False
            clients.append(self)

        @staticmethod
        def set_missing_host_key_policy(_policy) -> None:
            return None

        @staticmethod
        def connect(*_args, **_kwargs) -> None:
            return None

        def open_sftp(self):
            return self.sftp

        def close(self) -> None:
            self.closed = True

    fake_paramiko = ModuleType("paramiko")
    fake_paramiko.SSHClient = FakeSSHClient
    fake_paramiko.AutoAddPolicy = lambda: object()
    monkeypatch.setitem(sys.modules, "paramiko", fake_paramiko)
    target = tmp_path / "data.zip"
    target.write_text("existing", encoding="utf-8")

    def on_progress(_transferred: int, _total: int) -> None:
        nonlocal cancelled
        cancelled = True

    engine = RemoteSyncEngine("edge-a", 22, "operator", "secret", cfg=_Config({}))
    with pytest.raises(RemoteSyncCancelled):
        engine.pull_dataset(
            "/remote/data.zip",
            str(tmp_path),
            progress_callback=on_progress,
            should_cancel=lambda: cancelled,
        )

    assert target.read_text(encoding="utf-8") == "existing"
    assert not (tmp_path / "data.zip.part").exists()
    assert clients[-1].sftp.closed is True
    assert clients[-1].closed is True


def test_anonymizer_stops_between_images(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("YOLOV8_IMAGE_EXTENSIONS", ".fixture")
    image_a = tmp_path / "a.fixture"
    image_b = tmp_path / "b.fixture"
    image_a.write_bytes(b"a")
    image_b.write_bytes(b"b")
    calls: list[str] = []
    cancelled = False

    def model(path: str, **_kwargs):
        nonlocal cancelled
        calls.append(path)
        cancelled = True
        return []

    result = DataAnonymizer().batch_process(
        str(tmp_path),
        model,
        should_cancel=lambda: cancelled,
    )

    assert calls == [str(image_a)]
    assert result == {"processed": 0, "failed": 0, "total": 2}
