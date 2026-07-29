import hashlib

import pytest

from yolov8.utils.system.backup_manager import BackupManager


def test_backup_file_hash_uses_sha256(tmp_path):
    manager = BackupManager(str(tmp_path / "backups"))
    source = tmp_path / "source.bin"
    source.write_bytes(b"source")

    digest = manager._calculate_file_hash(source)

    assert digest == hashlib.sha256(b"source").hexdigest()


def test_backup_directory_hash_changes_when_file_is_renamed(tmp_path):
    manager = BackupManager(str(tmp_path / "backups"))
    source = tmp_path / "source"
    source.mkdir()
    original = source / "first.txt"
    original.write_text("same content", encoding="utf-8")
    before = manager._calculate_file_hash(source)

    original.rename(source / "renamed.txt")
    after = manager._calculate_file_hash(source)

    assert after != before


def test_backup_directory_hash_tracks_empty_directories(tmp_path):
    manager = BackupManager(str(tmp_path / "backups"))
    source = tmp_path / "source"
    source.mkdir()
    before = manager._calculate_file_hash(source)

    (source / "empty").mkdir()
    after = manager._calculate_file_hash(source)

    assert after != before


def test_backup_hash_rejects_missing_path(tmp_path):
    manager = BackupManager(str(tmp_path / "backups"))

    with pytest.raises(ValueError, match="不受支持路径"):
        manager._calculate_file_hash(tmp_path / "missing")
