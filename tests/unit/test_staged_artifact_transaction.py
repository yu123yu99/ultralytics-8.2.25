from __future__ import annotations

import errno
import os
from pathlib import Path

import pytest

from yolov8.utils.common.filesystem_retry import FilesystemRetrySettings
from yolov8.utils.common import staged_artifact_transaction as module
from yolov8.utils.common.staged_artifact_transaction import (
    ArtifactRollbackError,
    StagedArtifactTransaction,
)


def _transaction() -> StagedArtifactTransaction:
    return StagedArtifactTransaction(FilesystemRetrySettings(2, 0))


def test_staged_transaction_retries_transient_replace(tmp_path, monkeypatch) -> None:
    staged = tmp_path / "staged.txt"
    destination = tmp_path / "destination.txt"
    staged.write_text("new", encoding="utf-8")
    destination.write_text("old", encoding="utf-8")
    real_replace = os.replace
    attempts = 0

    def transient_replace(source, target):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise PermissionError("simulated sharing conflict")
        return real_replace(source, target)

    monkeypatch.setattr(module.os, "replace", transient_replace)

    _transaction().commit([(staged, destination)])

    assert attempts == 2
    assert destination.read_text(encoding="utf-8") == "new"
    assert not list(tmp_path.glob(".*.backup_*"))


def test_staged_transaction_restores_prior_pair_on_late_failure(
    tmp_path,
    monkeypatch,
) -> None:
    staged_image = tmp_path / "staged-image"
    staged_label = tmp_path / "staged-label"
    image = tmp_path / "sample.jpg"
    label = tmp_path / "sample.txt"
    staged_image.write_bytes(b"new-image")
    staged_label.write_text("new-label", encoding="utf-8")
    image.write_bytes(b"old-image")
    label.write_text("old-label", encoding="utf-8")
    real_replace = os.replace

    def fail_label_commit(source, target):
        if Path(source) == staged_label and Path(target) == label:
            raise OSError(errno.ENOSPC, "simulated full disk")
        return real_replace(source, target)

    monkeypatch.setattr(module.os, "replace", fail_label_commit)

    with pytest.raises(OSError) as raised:
        _transaction().commit(
            [(staged_image, image), (staged_label, label)]
        )

    assert raised.value.errno == errno.ENOSPC
    assert image.read_bytes() == b"old-image"
    assert label.read_text(encoding="utf-8") == "old-label"
    assert not list(tmp_path.glob(".*.backup_*"))


def test_staged_transaction_preserves_backup_when_rollback_fails(
    tmp_path,
    monkeypatch,
) -> None:
    staged_image = tmp_path / "staged-image"
    staged_label = tmp_path / "staged-label"
    image = tmp_path / "sample.jpg"
    label = tmp_path / "sample.txt"
    staged_image.write_bytes(b"new-image")
    staged_label.write_text("new-label", encoding="utf-8")
    image.write_bytes(b"old-image")
    label.write_text("old-label", encoding="utf-8")
    real_replace = os.replace

    def fail_commit_and_restore(source, target):
        source_path = Path(source)
        target_path = Path(target)
        if source_path == staged_label and target_path == label:
            raise OSError(errno.ENOSPC, "simulated label commit failure")
        if source_path.name.startswith(".sample.jpg.backup_"):
            raise PermissionError("simulated persistent rollback conflict")
        return real_replace(source, target)

    monkeypatch.setattr(module.os, "replace", fail_commit_and_restore)

    with pytest.raises(ArtifactRollbackError) as raised:
        _transaction().commit(
            [(staged_image, image), (staged_label, label)]
        )

    recovery_paths = raised.value.recovery_paths
    assert recovery_paths
    assert any(path.read_bytes() == b"old-image" for path in recovery_paths)
    assert image.read_bytes() == b"new-image"
