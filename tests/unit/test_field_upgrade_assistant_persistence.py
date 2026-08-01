from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import pytest

from yolov8.utils import ops_field_upgrade_assistant as module


class _FrozenDatetime:
    @classmethod
    def now(cls):
        return datetime(2026, 7, 30, 20, 5, 16, 453367)


def _prepare_package(root: Path, name: str = "formal") -> Path:
    package = root / "runs" / "deployment_packages" / name
    package.mkdir(parents=True)
    (package / "model.pt").write_bytes(b"model")
    (package / "config.yaml").write_text("prediction: {}\n", encoding="utf-8")
    (package / "manifest.json").write_text(
        json.dumps({"model": "model.pt", "config": "config.yaml"}),
        encoding="utf-8",
    )
    return package


def test_latest_field_package_ignores_hidden_staging_directories(tmp_path):
    package = _prepare_package(tmp_path)
    hidden = tmp_path / "runs" / "deployment_packages" / ".staging"
    hidden.mkdir()
    newer = package.stat().st_mtime + 10
    os.utime(hidden, (newer, newer))

    assert module._resolve_latest_field_delivery_package(tmp_path) == package


def test_upgrade_reports_are_unique_and_atomically_published(tmp_path, monkeypatch):
    package = _prepare_package(tmp_path)
    current_model = tmp_path / "current.pt"
    current_model.write_bytes(b"current")
    monkeypatch.setattr(module, "datetime", _FrozenDatetime)

    first = module.run_field_upgrade_assistant(
        package,
        project_root=tmp_path,
        current_model_path=current_model,
        report_dir="reports",
    )
    second = module.run_field_upgrade_assistant(
        package,
        project_root=tmp_path,
        current_model_path=current_model,
        report_dir="reports",
    )

    assert first.check_id != second.check_id
    assert first.report_path != second.report_path
    assert Path(first.report_path).is_file()
    assert Path(second.report_path).is_file()
    assert not list((tmp_path / "reports").glob(".tmp_*.tmp"))


def test_upgrade_assistant_surfaces_report_publication_failure(
    tmp_path,
    monkeypatch,
):
    package = _prepare_package(tmp_path)
    current_model = tmp_path / "current.pt"
    current_model.write_bytes(b"current")
    monkeypatch.setattr(module, "atomic_write", lambda *_args, **_kwargs: False)

    with pytest.raises(OSError, match="failed to publish field upgrade report"):
        module.run_field_upgrade_assistant(
            package,
            project_root=tmp_path,
            current_model_path=current_model,
            report_dir="reports",
        )
