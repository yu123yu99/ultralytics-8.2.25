import os
from pathlib import Path

import pytest

from yolov8.utils.common.atomic_directory import AtomicDirectoryPublisher
from yolov8.utils.common.filesystem_retry import FilesystemRetrySettings


def _publisher() -> AtomicDirectoryPublisher:
    return AtomicDirectoryPublisher(
        FilesystemRetrySettings(attempts=1, delay_seconds=0),
    )


def test_atomic_directory_publish_replaces_completed_tree(tmp_path: Path) -> None:
    destination = tmp_path / "dataset"
    staging = tmp_path / ".dataset.staging_test"
    destination.mkdir()
    staging.mkdir()
    (destination / "old.txt").write_text("old", encoding="utf-8")
    (staging / "new.txt").write_text("new", encoding="utf-8")

    published = _publisher().publish(staging, destination)

    assert published == destination.resolve()
    assert not staging.exists()
    assert not (destination / "old.txt").exists()
    assert (destination / "new.txt").read_text(encoding="utf-8") == "new"
    assert not list(tmp_path.glob(".dataset.backup_*"))


def test_atomic_directory_publish_rolls_back_failed_install(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    destination = tmp_path / "dataset"
    staging = tmp_path / ".dataset.staging_test"
    destination.mkdir()
    staging.mkdir()
    (destination / "old.txt").write_text("old", encoding="utf-8")
    (staging / "new.txt").write_text("new", encoding="utf-8")
    publisher = _publisher()

    def replace(source: Path, target: Path) -> None:
        if source == staging.resolve() and target == destination.resolve():
            raise PermissionError("simulated publication failure")
        os.replace(source, target)

    monkeypatch.setattr(publisher, "_replace", replace)

    with pytest.raises(PermissionError, match="simulated publication failure"):
        publisher.publish(staging, destination)

    assert (destination / "old.txt").read_text(encoding="utf-8") == "old"
    assert (staging / "new.txt").read_text(encoding="utf-8") == "new"
    assert not list(tmp_path.glob(".dataset.backup_*"))


def test_atomic_directory_rejects_identical_staging_and_destination(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "dataset"
    destination.mkdir()

    with pytest.raises(ValueError, match="must be different"):
        _publisher().publish(destination, destination)
