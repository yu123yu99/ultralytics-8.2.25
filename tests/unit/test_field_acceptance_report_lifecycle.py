from __future__ import annotations

import json
import multiprocessing
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import pytest
import yaml

import yolov8.governance.field_acceptance_report_repository as repository
from yolov8.governance.field_acceptance_report_config import (
    FieldAcceptanceReportSettings,
)
from yolov8.governance.field_acceptance_report_repository import (
    FieldAcceptanceReportDraft,
    archive_field_acceptance_report_record,
    load_field_acceptance_reports,
    persist_field_acceptance_report,
    update_field_acceptance_report_record,
)
from yolov8.utils.common.filesystem_retry import FilesystemRetrySettings
from yolov8.utils.ops_feature_hub_compat_paths import _field_acceptance_index_path


def _settings(root: Path, *, max_records: int = 100) -> FieldAcceptanceReportSettings:
    return FieldAcceptanceReportSettings(
        output_dir=root / "runs" / "ops_center" / "field_acceptance_reports",
        archive_dir_name="archive",
        staging_dir_name=".field_acceptance_report_staging",
        lock_filename=".field-acceptance-report.lock",
        lock_timeout_ms=10_000,
        lock_poll_ms=10,
        max_records=max_records,
        io_chunk_bytes=7,
        retry=FilesystemRetrySettings(attempts=1, delay_seconds=0),
    )


def _draft(label: str = "A") -> FieldAcceptanceReportDraft:
    markdown = f"# 验收报告 {label}\n\n- 状态：通过\n"
    return FieldAcceptanceReportDraft(
        generated_at="2026-07-22 12:00:00",
        summary=f"验收 {label}",
        health_failures=0,
        camera_count=1,
        alert_rule_count=2,
        backup_count=3,
        markdown_text=markdown,
        html_text=f"<html><body>{label}</body></html>",
        pdf_title="验收报告",
        pdf_lines=[label],
        json_extra={"label": label},
    )


def _persist_process(root_text: str, label: str) -> str:
    root = Path(root_text)
    return persist_field_acceptance_report(
        _draft(label),
        project_root=root,
        settings=_settings(root),
    ).report_id


def _artifact_bytes(record) -> dict[str, bytes]:
    return {
        field_name: Path(getattr(record, field_name)).read_bytes()
        for field_name in ("markdown_path", "html_path", "pdf_path", "json_path")
    }


def _artifact_paths(record) -> list[Path]:
    return [
        Path(getattr(record, field_name))
        for field_name in ("markdown_path", "html_path", "pdf_path", "json_path")
    ]


def test_generate_uses_unique_ids_even_with_fixed_clock(monkeypatch, tmp_path):
    class FixedDatetime:
        @classmethod
        def now(cls):
            return datetime(2026, 7, 22, 12, 0, 0)

    monkeypatch.setattr(repository, "datetime", FixedDatetime)
    first = persist_field_acceptance_report(
        _draft("first"), project_root=tmp_path, settings=_settings(tmp_path)
    )
    second = persist_field_acceptance_report(
        _draft("second"), project_root=tmp_path, settings=_settings(tmp_path)
    )

    assert first.report_id != second.report_id
    assert Path(first.markdown_path).read_text(encoding="utf-8").startswith("# 验收报告 first")
    assert Path(second.markdown_path).read_text(encoding="utf-8").startswith("# 验收报告 second")
    assert [item.report_id for item in load_field_acceptance_reports(project_root=tmp_path)] == [
        second.report_id,
        first.report_id,
    ]


def test_generate_failure_before_commit_leaves_no_partial_artifacts(monkeypatch, tmp_path):
    monkeypatch.setattr(
        repository,
        "_write_pdf_report",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("pdf failed")),
    )

    with pytest.raises(OSError, match="pdf failed"):
        persist_field_acceptance_report(
            _draft(), project_root=tmp_path, settings=_settings(tmp_path)
        )

    output_dir = _settings(tmp_path).output_dir
    assert not output_dir.exists() or not list(output_dir.glob("field_acceptance_*"))
    assert not _field_acceptance_index_path(tmp_path).exists()
    assert not list(tmp_path.rglob(".field_acceptance_report_staging"))


def test_generate_publication_failure_rolls_back_all_artifacts(monkeypatch, tmp_path):
    import yolov8.utils.common.artifact_bundle_transaction as transaction_module

    real_replace = transaction_module.os.replace
    calls = 0

    def fail_fourth_publish(source, destination):
        nonlocal calls
        calls += 1
        if calls == 4:
            raise OSError("publish failed")
        return real_replace(source, destination)

    monkeypatch.setattr(transaction_module.os, "replace", fail_fourth_publish)
    with pytest.raises(OSError, match="publish failed"):
        persist_field_acceptance_report(
            _draft(), project_root=tmp_path, settings=_settings(tmp_path)
        )

    output_dir = _settings(tmp_path).output_dir
    assert not output_dir.exists() or not list(output_dir.glob("field_acceptance_*"))
    assert not _field_acceptance_index_path(tmp_path).exists()


def test_update_publication_failure_restores_index_and_json(monkeypatch, tmp_path):
    import yolov8.utils.common.artifact_bundle_transaction as transaction_module

    record = persist_field_acceptance_report(
        _draft(), project_root=tmp_path, settings=_settings(tmp_path)
    )
    index_path = _field_acceptance_index_path(tmp_path)
    before_index = index_path.read_bytes()
    before_json = Path(record.json_path).read_bytes()
    real_replace = transaction_module.os.replace
    calls = 0

    def fail_index_publish(source, destination):
        nonlocal calls
        calls += 1
        if calls == 4:
            raise OSError("index publish failed")
        return real_replace(source, destination)

    monkeypatch.setattr(transaction_module.os, "replace", fail_index_publish)
    with pytest.raises(OSError, match="index publish failed"):
        update_field_acceptance_report_record(
            record.report_id,
            project_root=tmp_path,
            signed_by="负责人",
            note="已验收",
            settings=_settings(tmp_path),
        )

    assert index_path.read_bytes() == before_index
    assert Path(record.json_path).read_bytes() == before_json


def test_archive_publication_failure_removes_partial_archive_and_restores_metadata(
    monkeypatch, tmp_path
):
    import yolov8.utils.common.artifact_bundle_transaction as transaction_module

    record = persist_field_acceptance_report(
        _draft(), project_root=tmp_path, settings=_settings(tmp_path)
    )
    index_path = _field_acceptance_index_path(tmp_path)
    before_index = index_path.read_bytes()
    before_json = Path(record.json_path).read_bytes()
    archive_dir = Path(record.markdown_path).parent / "archive" / record.report_id
    real_replace = transaction_module.os.replace
    calls = 0

    def fail_index_publish(source, destination):
        nonlocal calls
        calls += 1
        if calls == 5:
            raise OSError("archive index failed")
        return real_replace(source, destination)

    monkeypatch.setattr(transaction_module.os, "replace", fail_index_publish)
    with pytest.raises(OSError, match="archive index failed"):
        archive_field_acceptance_report_record(
            record.report_id,
            project_root=tmp_path,
            settings=_settings(tmp_path),
        )

    assert not archive_dir.exists()
    assert index_path.read_bytes() == before_index
    assert Path(record.json_path).read_bytes() == before_json


def test_archive_rejects_missing_source_without_state_change(tmp_path):
    record = persist_field_acceptance_report(
        _draft(), project_root=tmp_path, settings=_settings(tmp_path)
    )
    Path(record.pdf_path).unlink()
    index_path = _field_acceptance_index_path(tmp_path)
    before_index = index_path.read_bytes()

    with pytest.raises(FileNotFoundError, match="report file is missing"):
        archive_field_acceptance_report_record(
            record.report_id,
            project_root=tmp_path,
            settings=_settings(tmp_path),
        )

    assert index_path.read_bytes() == before_index
    assert not (Path(record.markdown_path).parent / "archive" / record.report_id).exists()


def test_archive_publishes_complete_bundle_and_consistent_metadata(tmp_path):
    record = persist_field_acceptance_report(
        _draft(), project_root=tmp_path, settings=_settings(tmp_path)
    )
    updated = archive_field_acceptance_report_record(
        record.report_id,
        project_root=tmp_path,
        settings=_settings(tmp_path),
    )

    archive_dir = Path(updated.archive_dir)
    assert updated.archived is True
    assert updated.archived_at
    assert sorted(path.suffix for path in archive_dir.iterdir()) == [".html", ".json", ".md", ".pdf"]
    source_json = json.loads(Path(updated.json_path).read_text(encoding="utf-8"))
    archive_json = json.loads((archive_dir / Path(updated.json_path).name).read_text(encoding="utf-8"))
    assert source_json["archived"] is True
    assert archive_json["archive_dir"] == str(archive_dir)
    assert asdict(load_field_acceptance_reports(project_root=tmp_path)[0]) == asdict(updated)


def test_thread_and_process_concurrency_preserve_every_report(tmp_path):
    settings = _settings(tmp_path)
    with ThreadPoolExecutor(max_workers=8) as executor:
        thread_ids = list(
            executor.map(
                lambda label: persist_field_acceptance_report(
                    _draft(label),
                    project_root=tmp_path,
                    settings=settings,
                ).report_id,
                [f"thread-{index}" for index in range(12)],
            )
        )

    context = multiprocessing.get_context("spawn")
    with context.Pool(4) as pool:
        process_ids = pool.starmap(
            _persist_process,
            [(str(tmp_path), f"process-{index}") for index in range(4)],
        )

    records = load_field_acceptance_reports(project_root=tmp_path)
    expected_ids = set(thread_ids + process_ids)
    assert len(expected_ids) == 16
    assert {record.report_id for record in records} == expected_ids
    assert all(all(path.is_file() for path in _artifact_paths(record)) for record in records)


def test_corrupt_index_and_report_json_are_rejected(tmp_path):
    index_path = _field_acceptance_index_path(tmp_path)
    index_path.parent.mkdir(parents=True)
    index_path.write_text("{broken", encoding="utf-8")
    with pytest.raises(ValueError, match="index is unreadable"):
        load_field_acceptance_reports(project_root=tmp_path)

    index_path.unlink()
    record = persist_field_acceptance_report(
        _draft(), project_root=tmp_path, settings=_settings(tmp_path)
    )
    before_index = index_path.read_bytes()
    Path(record.json_path).write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="must contain an object"):
        update_field_acceptance_report_record(
            record.report_id,
            project_root=tmp_path,
            note="不可提交",
            settings=_settings(tmp_path),
        )
    assert index_path.read_bytes() == before_index


def test_update_rejects_invalid_status_and_index_json_path_mismatch(tmp_path):
    record = persist_field_acceptance_report(
        _draft(), project_root=tmp_path, settings=_settings(tmp_path)
    )
    index_path = _field_acceptance_index_path(tmp_path)
    before_index = index_path.read_bytes()
    before_json = Path(record.json_path).read_bytes()

    with pytest.raises(ValueError, match="unsupported.*signature status"):
        update_field_acceptance_report_record(
            record.report_id,
            project_root=tmp_path,
            signature_status="unknown",
            settings=_settings(tmp_path),
        )
    assert index_path.read_bytes() == before_index
    assert Path(record.json_path).read_bytes() == before_json

    payload = json.loads(before_json)
    payload["markdown_path"] = str(tmp_path / "unrelated.md")
    Path(record.json_path).write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="JSON path mismatch"):
        update_field_acceptance_report_record(
            record.report_id,
            project_root=tmp_path,
            note="must not persist",
            settings=_settings(tmp_path),
        )
    assert index_path.read_bytes() == before_index


def test_retention_removes_only_evicted_managed_report_files(tmp_path):
    settings = _settings(tmp_path, max_records=1)
    first = persist_field_acceptance_report(
        _draft("old"), project_root=tmp_path, settings=settings
    )
    second = persist_field_acceptance_report(
        _draft("new"), project_root=tmp_path, settings=settings
    )

    assert all(not path.exists() for path in _artifact_paths(first))
    assert all(path.is_file() for path in _artifact_paths(second))
    assert [item.report_id for item in load_field_acceptance_reports(project_root=tmp_path)] == [
        second.report_id
    ]


def test_unsafe_report_ids_are_rejected_before_filesystem_changes(tmp_path):
    with pytest.raises(ValueError, match="invalid field-acceptance report id"):
        update_field_acceptance_report_record(
            "../escape",
            project_root=tmp_path,
            note="bad",
            settings=_settings(tmp_path),
        )
    assert not _field_acceptance_index_path(tmp_path).exists()


def test_field_acceptance_report_config_is_synced_and_validated(tmp_path):
    project_root = Path(__file__).resolve().parents[2]
    config_paths = [
        project_root / "config.yaml",
        project_root / "config.example.yaml",
        project_root / "yolov8" / "config.yaml",
    ]
    sections = [
        yaml.safe_load(path.read_text(encoding="utf-8"))["ops"]["field_acceptance_reports"]
        for path in config_paths
    ]
    assert sections[0] == sections[1] == sections[2]

    class Config:
        def __init__(self, values):
            self.values = values

        def get(self, key, default=None):
            return self.values.get(key, default)

    values = {
        **{f"ops.field_acceptance_reports.{key}": value for key, value in sections[0].items()},
        "filesystem_persistence.retry_attempts": 1,
        "filesystem_persistence.retry_delay_seconds": 0,
    }
    loaded = FieldAcceptanceReportSettings.from_config(tmp_path, Config(values))
    assert loaded.output_dir == (tmp_path / sections[0]["output_dir"]).resolve()
    values["ops.field_acceptance_reports.max_records"] = 0
    with pytest.raises(ValueError, match="max_records"):
        FieldAcceptanceReportSettings.from_config(tmp_path, Config(values))
