from __future__ import annotations

import os
import sqlite3
import time
from pathlib import Path

import pytest
import yaml

from yolov8.core.data_retention_manager import DataRetentionManager


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATHS = (
    PROJECT_ROOT / "config.yaml",
    PROJECT_ROOT / "config.example.yaml",
    PROJECT_ROOT / "yolov8" / "config.yaml",
    PROJECT_ROOT / "yolov8" / "config" / "default_config.yaml",
    PROJECT_ROOT / "yolov8" / "deployment" / "package" / "configs" / "config.yaml",
    PROJECT_ROOT / "assets" / "config" / "config.yaml",
)


class _Config:
    def __init__(self, values) -> None:
        self.values = dict(values)

    def get(self, key, default=None):
        return self.values.get(key, default)


def _config(clip_dir: Path, db_path: Path, **overrides) -> _Config:
    values = {
        "nvr.clip_dir": str(clip_dir),
        "audit.db_path": str(db_path),
        "retention.max_days": 1,
        "retention.min_free_gb": 0.0,
        "retention.check_interval_h": 1.0,
        "retention.initial_delay_sec": 0.0,
        "retention.shutdown_timeout_sec": 0.05,
        "retention.sqlite_timeout_sec": 1.0,
        "retention.clean_missing_db_references": True,
    }
    values.update(overrides)
    return _Config(values)


def _create_audit_db(path: Path, clip_paths: list[Path]) -> None:
    connection = sqlite3.connect(path)
    try:
        connection.execute(
            "CREATE TABLE alert_events (id INTEGER PRIMARY KEY, clip_path TEXT)"
        )
        connection.executemany(
            "INSERT INTO alert_events (clip_path) VALUES (?)",
            [(str(clip_path),) for clip_path in clip_paths],
        )
        connection.commit()
    finally:
        connection.close()


def _db_paths(path: Path) -> list[str | None]:
    connection = sqlite3.connect(path)
    try:
        return [
            row[0]
            for row in connection.execute(
                "SELECT clip_path FROM alert_events ORDER BY id"
            ).fetchall()
        ]
    finally:
        connection.close()


def _create_full_audit_db(path: Path, clip_path: Path) -> None:
    connection = sqlite3.connect(path)
    try:
        connection.execute(
            "CREATE TABLE alert_events ("
            "id INTEGER PRIMARY KEY, clip_path TEXT, clip_status TEXT NOT NULL)"
        )
        connection.execute(
            "INSERT INTO alert_events (clip_path, clip_status) VALUES (?, 'ready')",
            (str(clip_path),),
        )
        connection.commit()
    finally:
        connection.close()


def test_retention_cleans_only_the_exact_deleted_clip_path(tmp_path) -> None:
    clip_dir = tmp_path / "clips"
    old_clip = clip_dir / "camera_0" / "same.mp4"
    current_clip = clip_dir / "camera_1" / "same.mp4"
    old_clip.parent.mkdir(parents=True)
    current_clip.parent.mkdir(parents=True)
    old_clip.write_bytes(b"old")
    current_clip.write_bytes(b"current")
    expired = time.time() - 2 * 86400
    os.utime(old_clip, (expired, expired))
    db_path = tmp_path / "audit.sqlite"
    _create_audit_db(db_path, [old_clip, current_clip])

    stats = DataRetentionManager(_config(clip_dir, db_path)).run_now()

    assert stats.deleted_files == 1
    assert stats.orphan_records_cleaned == 1
    assert not old_clip.exists()
    assert current_clip.exists()
    assert _db_paths(db_path) == [None, str(current_clip)]


def test_retention_cleans_missing_db_references_without_new_deletion(tmp_path) -> None:
    clip_dir = tmp_path / "clips"
    clip_dir.mkdir()
    missing_clip = clip_dir / "manually_removed.mp4"
    db_path = tmp_path / "audit.sqlite"
    _create_audit_db(db_path, [missing_clip])

    stats = DataRetentionManager(_config(clip_dir, db_path)).run_now()

    assert stats.deleted_files == 0
    assert stats.orphan_records_cleaned == 1
    assert _db_paths(db_path) == [None]


def test_retention_marks_full_audit_records_as_expired(tmp_path) -> None:
    clip_dir = tmp_path / "clips"
    clip_dir.mkdir()
    missing_clip = clip_dir / "expired.mp4"
    db_path = tmp_path / "audit.sqlite"
    _create_full_audit_db(db_path, missing_clip)

    stats = DataRetentionManager(_config(clip_dir, db_path)).run_now()

    connection = sqlite3.connect(db_path)
    try:
        row = connection.execute(
            "SELECT clip_path, clip_status FROM alert_events"
        ).fetchone()
    finally:
        connection.close()
    assert stats.orphan_records_cleaned == 1
    assert row == (None, "expired")


def test_retention_does_not_delete_active_nvr_staging_files(tmp_path) -> None:
    clip_dir = tmp_path / "clips"
    staging_clip = clip_dir / ".staging" / "active.part.mp4"
    expired_clip = clip_dir / "camera_0" / "expired.mp4"
    staging_clip.parent.mkdir(parents=True)
    expired_clip.parent.mkdir(parents=True)
    staging_clip.write_bytes(b"partial")
    expired_clip.write_bytes(b"expired")
    expired = time.time() - 2 * 86400
    os.utime(staging_clip, (expired, expired))
    os.utime(expired_clip, (expired, expired))

    stats = DataRetentionManager(
        _config(clip_dir, tmp_path / "audit.sqlite")
    ).run_now()

    assert stats.deleted_files == 1
    assert staging_clip.exists()
    assert not expired_clip.exists()


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("retention.max_days", -1),
        ("retention.min_free_gb", -0.1),
        ("retention.check_interval_h", 0),
    ],
)
def test_retention_rejects_destructive_or_invalid_policy_values(
    tmp_path,
    key,
    value,
) -> None:
    clip_dir = tmp_path / "clips"
    clip_dir.mkdir()
    clip = clip_dir / "fresh.mp4"
    clip.write_bytes(b"fresh")
    db_path = tmp_path / "audit.sqlite"
    manager = DataRetentionManager(_config(clip_dir, db_path, **{key: value}))

    stats = manager.run_now()

    assert stats.error_msg
    assert clip.exists()


def test_retention_stop_uses_configured_timeout_and_reports_live_thread(
    tmp_path,
) -> None:
    manager = DataRetentionManager(
        _config(tmp_path / "clips", tmp_path / "audit.sqlite")
    )
    join_timeouts: list[float] = []

    class StuckThread:
        def join(self, timeout=None):
            join_timeouts.append(timeout)

        @staticmethod
        def is_alive():
            return True

    manager._thread = StuckThread()
    manager._running = True

    assert manager.stop() is False
    assert join_timeouts == [0.05]
    assert manager._thread is not None


def test_retention_callbacks_are_unique_and_cannot_mutate_saved_stats(
    tmp_path,
) -> None:
    clip_dir = tmp_path / "clips"
    db_path = tmp_path / "audit.sqlite"
    manager = DataRetentionManager(_config(clip_dir, db_path))
    callback_calls: list[int] = []

    def callback(stats) -> None:
        callback_calls.append(stats.deleted_files)
        stats.deleted_files = 999

    manager.register_done_callback(callback)
    manager.register_done_callback(callback)
    result = manager.run_now()

    assert callback_calls == [0]
    assert result.deleted_files == 0
    assert manager.get_storage_stats()["deleted_files"] == 0


@pytest.mark.parametrize(
    "unsafe_dir",
    tuple(dict.fromkeys((Path.cwd(), Path(Path.cwd().anchor), Path.home()))),
)
def test_retention_rejects_unsafe_clip_roots(tmp_path, unsafe_dir) -> None:
    manager = DataRetentionManager(
        _config(unsafe_dir, tmp_path / "audit.sqlite")
    )

    stats = manager.run_now()

    assert "Unsafe retention clip directory" in stats.error_msg


def test_retention_configuration_is_synced_across_runtime_sources() -> None:
    expected = {
        "max_days": 30,
        "min_free_gb": 10.0,
        "check_interval_h": 1.0,
        "initial_delay_sec": 30.0,
        "shutdown_timeout_sec": 5.0,
        "sqlite_timeout_sec": 30.0,
        "clean_missing_db_references": True,
    }

    for config_path in CONFIG_PATHS:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        assert config["retention"] == expected, config_path
        assert config["nvr"]["clip_dir"] == "data/nvr_clips", config_path
        assert config["audit"]["db_path"] == "data/audit.db", config_path
