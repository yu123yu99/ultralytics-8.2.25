from __future__ import annotations

import errno
import os
from pathlib import Path

import pytest

from yolov8.utils.common import artifact_bundle_transaction as module
from yolov8.utils.common.artifact_bundle_transaction import (
    ArtifactBundleItem,
    ArtifactBundleTransaction,
)
from yolov8.utils.common.filesystem_retry import FilesystemRetrySettings


def _transaction() -> ArtifactBundleTransaction:
    return ArtifactBundleTransaction(FilesystemRetrySettings(1, 0))


def test_bundle_transaction_can_publish_file_and_remove_stale_peer(tmp_path) -> None:
    staged = tmp_path / "staged.onnx"
    target = tmp_path / "model.onnx"
    stale = tmp_path / "model.engine"
    staged.write_bytes(b"new-onnx")
    target.write_bytes(b"old-onnx")
    stale.write_bytes(b"old-engine")

    _transaction().commit(
        [
            ArtifactBundleItem(staged, target),
            ArtifactBundleItem(None, stale),
        ]
    )

    assert target.read_bytes() == b"new-onnx"
    assert not stale.exists()
    assert not list(tmp_path.glob(".*.bundle-backup-*"))


def test_bundle_transaction_restores_published_and_removed_paths_on_failure(
    tmp_path,
    monkeypatch,
) -> None:
    staged_onnx = tmp_path / "staged.onnx"
    staged_report = tmp_path / "staged.json"
    onnx_target = tmp_path / "model.onnx"
    report_target = tmp_path / "report.json"
    engine_target = tmp_path / "model.engine"
    staged_onnx.write_bytes(b"new-onnx")
    staged_report.write_text("new-report", encoding="utf-8")
    onnx_target.write_bytes(b"old-onnx")
    report_target.write_text("old-report", encoding="utf-8")
    engine_target.write_bytes(b"old-engine")
    real_replace = os.replace

    def fail_second_publication(source, destination):
        if Path(source) == staged_report and Path(destination) == report_target:
            raise OSError(errno.ENOSPC, "simulated full disk")
        return real_replace(source, destination)

    monkeypatch.setattr(module.os, "replace", fail_second_publication)

    with pytest.raises(OSError, match="simulated full disk"):
        _transaction().commit(
            [
                ArtifactBundleItem(staged_onnx, onnx_target),
                ArtifactBundleItem(None, engine_target),
                ArtifactBundleItem(staged_report, report_target),
            ]
        )

    assert onnx_target.read_bytes() == b"old-onnx"
    assert engine_target.read_bytes() == b"old-engine"
    assert report_target.read_text(encoding="utf-8") == "old-report"
    assert not list(tmp_path.glob(".*.bundle-backup-*"))
