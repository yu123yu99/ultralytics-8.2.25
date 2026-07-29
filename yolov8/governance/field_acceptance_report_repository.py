"""Locked, transactional lifecycle repository for field-acceptance reports."""

from __future__ import annotations

import json
import logging
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from yolov8.governance.field_acceptance_report_config import (
    FieldAcceptanceReportSettings,
)
from yolov8.utils.common.artifact_bundle_transaction import (
    ArtifactBundleItem,
    ArtifactBundleTransaction,
)
from yolov8.utils.common.filesystem_retry import retry_filesystem_access_error
from yolov8.utils.common.interprocess_file_lock import interprocess_file_lock
from yolov8.utils.ops_feature_hub_compat_common import _now_text, _write_json
from yolov8.utils.ops_feature_hub_compat_paths import _field_acceptance_index_path
from yolov8.utils.ops_feature_hub_compat_state import (
    _mark_ops_ledger_sync_pending_for_path,
)
from yolov8.utils.ops_feature_hub_records_core import FieldAcceptanceReport
from yolov8.utils.ops_report_writers import _write_pdf_report

CancellationCheck = Callable[[], bool]
ProgressCallback = Callable[[int, str], None]
_REPORT_PATH_FIELDS = ("markdown_path", "html_path", "pdf_path", "json_path")
_REPORT_FIELDS = {field.name for field in fields(FieldAcceptanceReport)}
_SIGNATURE_STATUSES = frozenset({"待签字", "已签字", "已退回"})
logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class FieldAcceptanceReportDraft:
    generated_at: str
    summary: str
    health_failures: int
    camera_count: int
    alert_rule_count: int
    backup_count: int
    markdown_text: str
    html_text: str
    pdf_title: str
    pdf_lines: Sequence[str]
    json_extra: Mapping[str, object]


def _check_cancelled(should_cancel: CancellationCheck | None) -> None:
    if should_cancel is not None and should_cancel():
        raise InterruptedError("field-acceptance report operation was cancelled")


def _emit_progress(
    progress: ProgressCallback | None,
    percent: int,
    message: str,
) -> None:
    if progress is not None:
        progress(max(0, min(int(percent), 100)), message)


def _validate_report_id(report_id: str) -> str:
    value = str(report_id or "").strip()
    if (
        not value
        or value in {".", ".."}
        or Path(value).name != value
        or "/" in value
        or "\\" in value
    ):
        raise ValueError(f"invalid field-acceptance report id: {report_id!r}")
    return value


def _new_report_id() -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return f"field_acceptance_{timestamp}_{uuid4().hex[:8]}"


def _resolve_output_dir(
    root: Path,
    output_dir: str | Path | None,
    settings: FieldAcceptanceReportSettings,
) -> Path:
    if output_dir is None:
        return settings.output_dir
    path = Path(output_dir).expanduser()
    if not path.is_absolute():
        path = root / path
    return path.resolve()


def _read_index(index_path: Path) -> tuple[dict, list[dict]]:
    if not index_path.is_file():
        return {}, []
    try:
        payload = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"field-acceptance index is unreadable: {index_path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"field-acceptance index must contain an object: {index_path}")
    rows = payload.get("reports", [])
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"field-acceptance index has invalid reports: {index_path}")
    report_ids: set[str] = set()
    for row in rows:
        try:
            record = FieldAcceptanceReport(**row)
        except TypeError as exc:
            raise ValueError(f"field-acceptance index contains an invalid report: {index_path}") from exc
        report_id = _validate_report_id(record.report_id)
        if report_id in report_ids:
            raise ValueError(f"field-acceptance index contains duplicate report id: {report_id}")
        report_ids.add(report_id)
    return payload, rows


def load_field_acceptance_reports(
    *,
    project_root: str | Path,
) -> list[FieldAcceptanceReport]:
    root = Path(project_root).expanduser().resolve()
    _, rows = _read_index(_field_acceptance_index_path(root))
    records = [FieldAcceptanceReport(**row) for row in rows]
    return sorted(records, key=lambda item: item.generated_at, reverse=True)


def _write_index(path: Path, payload: dict, rows: list[dict]) -> None:
    payload["reports"] = rows
    payload["updated_at"] = _now_text()
    _write_json(path, payload)


def _report_destinations(report_id: str, output_dir: Path) -> dict[str, Path]:
    return {
        "markdown_path": output_dir / f"{report_id}.md",
        "html_path": output_dir / f"{report_id}.html",
        "pdf_path": output_dir / f"{report_id}.pdf",
        "json_path": output_dir / f"{report_id}.json",
    }


def _managed_evicted_paths(
    evicted_rows: Sequence[dict],
    kept_rows: Sequence[dict],
    *,
    settings: FieldAcceptanceReportSettings,
) -> list[Path]:
    managed_root = settings.output_dir.resolve()
    kept = {
        str(Path(str(row.get(field_name, ""))).expanduser().resolve()).casefold()
        for row in kept_rows
        for field_name in ("markdown_path", "html_path", "pdf_path", "json_path")
        if str(row.get(field_name, "")).strip()
    }
    retired: dict[str, Path] = {}
    for row in evicted_rows:
        report_id = _validate_report_id(str(row.get("report_id", "")))
        expected = _report_destinations(report_id, managed_root)
        for field_name, expected_path in expected.items():
            text = str(row.get(field_name, "")).strip()
            if not text:
                continue
            candidate = Path(text).expanduser().resolve()
            key = str(candidate).casefold()
            if candidate == expected_path and key not in kept:
                retired[key] = candidate
    return list(retired.values())


def _transaction_path(destination: Path, settings: FieldAcceptanceReportSettings, token: str) -> Path:
    return destination.parent / settings.staging_dir_name / token / destination.name


def _cleanup_staging_dirs(paths: Sequence[Path], settings: FieldAcceptanceReportSettings) -> None:
    transaction_dirs = {path.parent for path in paths}
    for transaction_dir in transaction_dirs:
        staging_root = transaction_dir.parent
        if transaction_dir.exists():
            try:
                retry_filesystem_access_error(
                    lambda path=transaction_dir: shutil.rmtree(path),
                    settings.retry,
                )
            except OSError:
                logger.warning(
                    "Unable to remove field-acceptance staging directory %s",
                    transaction_dir,
                    exc_info=True,
                )
                continue
        try:
            staging_root.rmdir()
        except OSError:
            pass


def _validate_generated_bundle(
    report: FieldAcceptanceReport,
    index_path: Path,
) -> None:
    _, rows = _read_index(index_path)
    if not any(row.get("report_id") == report.report_id for row in rows):
        raise ValueError("published field-acceptance index omitted the new report")
    for path_text in (
        report.markdown_path,
        report.html_path,
        report.pdf_path,
        report.json_path,
    ):
        if not Path(path_text).is_file():
            raise FileNotFoundError(f"published field-acceptance artifact is missing: {path_text}")


def persist_field_acceptance_report(
    draft: FieldAcceptanceReportDraft,
    *,
    project_root: str | Path,
    output_dir: str | Path | None = None,
    should_cancel: CancellationCheck | None = None,
    progress: ProgressCallback | None = None,
    settings: FieldAcceptanceReportSettings | None = None,
) -> FieldAcceptanceReport:
    """Generate four report artifacts and the index as one transaction."""
    root = Path(project_root).expanduser().resolve()
    resolved_settings = settings or FieldAcceptanceReportSettings.from_config(root)
    final_output_dir = _resolve_output_dir(root, output_dir, resolved_settings)
    index_path = _field_acceptance_index_path(root)
    lock_path = index_path.parent / resolved_settings.lock_filename
    _check_cancelled(should_cancel)
    with interprocess_file_lock(
        lock_path,
        timeout_ms=resolved_settings.lock_timeout_ms,
        poll_ms=resolved_settings.lock_poll_ms,
        should_cancel=should_cancel,
    ):
        report_id = _new_report_id()
        destinations = _report_destinations(report_id, final_output_dir)
        report = FieldAcceptanceReport(
            report_id=report_id,
            generated_at=draft.generated_at,
            markdown_path=str(destinations["markdown_path"]),
            json_path=str(destinations["json_path"]),
            summary=draft.summary,
            health_failures=int(draft.health_failures),
            camera_count=int(draft.camera_count),
            alert_rule_count=int(draft.alert_rule_count),
            backup_count=int(draft.backup_count),
            html_path=str(destinations["html_path"]),
            pdf_path=str(destinations["pdf_path"]),
        )
        payload, existing_rows = _read_index(index_path)
        all_rows = [asdict(report), *existing_rows]
        kept_rows = all_rows[: resolved_settings.max_records]
        retired_paths = _managed_evicted_paths(
            all_rows[resolved_settings.max_records :],
            kept_rows,
            settings=resolved_settings,
        )
        token = uuid4().hex
        staged = {
            name: _transaction_path(destination, resolved_settings, token)
            for name, destination in destinations.items()
        }
        staged_index = _transaction_path(index_path, resolved_settings, token)
        staging_paths = [*staged.values(), staged_index]
        try:
            for path in staging_paths:
                path.parent.mkdir(parents=True, exist_ok=True)
            _emit_progress(progress, 65, "正在生成验收报告文件")
            staged["markdown_path"].write_text(draft.markdown_text, encoding="utf-8")
            staged["html_path"].write_text(draft.html_text, encoding="utf-8")
            _write_pdf_report(staged["pdf_path"], draft.pdf_title, list(draft.pdf_lines))
            json_payload = dict(draft.json_extra)
            json_payload.update(asdict(report))
            _write_json(staged["json_path"], json_payload)
            _write_index(staged_index, payload, kept_rows)
            _check_cancelled(should_cancel)
            _emit_progress(progress, 90, "正在提交验收报告")
            ArtifactBundleTransaction(resolved_settings.retry).commit(
                [
                    ArtifactBundleItem(staged[name], destination)
                    for name, destination in destinations.items()
                ]
                + [ArtifactBundleItem(staged_index, index_path)]
                + [ArtifactBundleItem(None, path) for path in retired_paths],
                validate=lambda: _validate_generated_bundle(report, index_path),
            )
        finally:
            _cleanup_staging_dirs(staging_paths, resolved_settings)
        _mark_ops_ledger_sync_pending_for_path(index_path)
    _emit_progress(progress, 100, "验收报告生成完成")
    return report


def _strict_report_json(path: Path, report_id: str) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"field-acceptance report JSON is missing: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"field-acceptance report JSON is unreadable: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"field-acceptance report JSON must contain an object: {path}")
    if str(payload.get("report_id", "")) != report_id:
        raise ValueError(f"field-acceptance report JSON id mismatch: {path}")
    return payload


def _validate_json_paths(payload: Mapping[str, object], row: Mapping[str, object]) -> None:
    for field_name in _REPORT_PATH_FIELDS:
        if str(payload.get(field_name, "")) != str(row.get(field_name, "")):
            raise ValueError(
                f"field-acceptance report JSON path mismatch: {field_name}"
            )


def _updated_row(
    row: dict,
    *,
    signature_status: str | None,
    signed_by: str | None,
    note: str | None,
    archived: bool | None,
    archived_at: str | None,
    archive_dir: str | Path | None,
) -> dict:
    updated = dict(row)
    if signature_status is not None:
        normalized_status = str(signature_status).strip()
        if normalized_status not in _SIGNATURE_STATUSES:
            raise ValueError(
                f"unsupported field-acceptance signature status: {signature_status!r}"
            )
        updated["signature_status"] = normalized_status
    if signed_by is not None:
        updated["signed_by"] = str(signed_by).strip()
        updated["signed_at"] = _now_text() if updated["signed_by"] else ""
    if note is not None:
        updated["note"] = str(note).strip()
    if archived is not None:
        updated["archived"] = bool(archived)
    if archived_at is not None:
        updated["archived_at"] = str(archived_at)
    if archive_dir is not None:
        updated["archive_dir"] = str(archive_dir)
    FieldAcceptanceReport(**updated)
    return updated


def _metadata_payload(payload: dict, row: dict) -> dict:
    updated = dict(payload)
    for name in _REPORT_FIELDS:
        if name in row:
            updated[name] = row[name]
    return updated


def update_field_acceptance_report_record(
    report_id: str,
    *,
    project_root: str | Path,
    signature_status: str | None = None,
    signed_by: str | None = None,
    note: str | None = None,
    archived: bool | None = None,
    archived_at: str | None = None,
    archive_dir: str | Path | None = None,
    should_cancel: CancellationCheck | None = None,
    progress: ProgressCallback | None = None,
    settings: FieldAcceptanceReportSettings | None = None,
) -> FieldAcceptanceReport:
    """Update index metadata and the report JSON as one transaction."""
    root = Path(project_root).expanduser().resolve()
    resolved_settings = settings or FieldAcceptanceReportSettings.from_config(root)
    safe_report_id = _validate_report_id(report_id)
    index_path = _field_acceptance_index_path(root)
    lock_path = index_path.parent / resolved_settings.lock_filename
    _check_cancelled(should_cancel)
    with interprocess_file_lock(
        lock_path,
        timeout_ms=resolved_settings.lock_timeout_ms,
        poll_ms=resolved_settings.lock_poll_ms,
        should_cancel=should_cancel,
    ):
        payload, rows = _read_index(index_path)
        target_index = next(
            (index for index, row in enumerate(rows) if row.get("report_id") == safe_report_id),
            None,
        )
        if target_index is None:
            raise ValueError(f"未找到验收报告: {safe_report_id}")
        updated_row = _updated_row(
            rows[target_index],
            signature_status=signature_status,
            signed_by=signed_by,
            note=note,
            archived=archived,
            archived_at=archived_at,
            archive_dir=archive_dir,
        )
        source_paths = _source_report_paths(FieldAcceptanceReport(**rows[target_index]))
        json_path = source_paths["json_path"]
        json_payload = _strict_report_json(json_path, safe_report_id)
        _validate_json_paths(json_payload, rows[target_index])
        rows[target_index] = updated_row
        token = uuid4().hex
        staged_index = _transaction_path(index_path, resolved_settings, token)
        staged_json = _transaction_path(json_path, resolved_settings, token)
        staging_paths = [staged_index, staged_json]
        try:
            for path in staging_paths:
                path.parent.mkdir(parents=True, exist_ok=True)
            _write_index(staged_index, payload, rows)
            _write_json(staged_json, _metadata_payload(json_payload, updated_row))
            _check_cancelled(should_cancel)
            _emit_progress(progress, 80, "正在提交验收报告元数据")
            ArtifactBundleTransaction(resolved_settings.retry).commit(
                [
                    ArtifactBundleItem(staged_json, json_path),
                    ArtifactBundleItem(staged_index, index_path),
                ]
            )
        finally:
            _cleanup_staging_dirs(staging_paths, resolved_settings)
        _mark_ops_ledger_sync_pending_for_path(index_path)
    _emit_progress(progress, 100, "验收报告元数据保存完成")
    return FieldAcceptanceReport(**updated_row)


def _source_report_paths(record: FieldAcceptanceReport) -> dict[str, Path]:
    report_id = _validate_report_id(record.report_id)
    paths = {
        "markdown_path": Path(record.markdown_path).expanduser().resolve(),
        "html_path": Path(record.html_path).expanduser().resolve(),
        "pdf_path": Path(record.pdf_path).expanduser().resolve(),
        "json_path": Path(record.json_path).expanduser().resolve(),
    }
    parent_dirs = {path.parent for path in paths.values()}
    if len(parent_dirs) != 1:
        raise ValueError(f"field-acceptance report files must share one directory: {report_id}")
    expected = _report_destinations(report_id, next(iter(parent_dirs)))
    for field_name, path in paths.items():
        if path != expected[field_name]:
            raise ValueError(f"unsafe field-acceptance report path: {path}")
        if not path.is_file():
            raise FileNotFoundError(f"field-acceptance report file is missing: {path}")
    return paths


def _copy_file(
    source: Path,
    destination: Path,
    *,
    chunk_bytes: int,
    should_cancel: CancellationCheck | None,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as source_handle, destination.open("xb") as target_handle:
        while True:
            _check_cancelled(should_cancel)
            chunk = source_handle.read(chunk_bytes)
            if not chunk:
                break
            target_handle.write(chunk)
    shutil.copystat(source, destination)


def archive_field_acceptance_report_record(
    report_id: str,
    *,
    project_root: str | Path,
    should_cancel: CancellationCheck | None = None,
    progress: ProgressCallback | None = None,
    settings: FieldAcceptanceReportSettings | None = None,
) -> FieldAcceptanceReport:
    """Archive all report files and metadata as one transaction."""
    root = Path(project_root).expanduser().resolve()
    resolved_settings = settings or FieldAcceptanceReportSettings.from_config(root)
    safe_report_id = _validate_report_id(report_id)
    index_path = _field_acceptance_index_path(root)
    lock_path = index_path.parent / resolved_settings.lock_filename
    _check_cancelled(should_cancel)
    with interprocess_file_lock(
        lock_path,
        timeout_ms=resolved_settings.lock_timeout_ms,
        poll_ms=resolved_settings.lock_poll_ms,
        should_cancel=should_cancel,
    ):
        payload, rows = _read_index(index_path)
        target_index = next(
            (index for index, row in enumerate(rows) if row.get("report_id") == safe_report_id),
            None,
        )
        if target_index is None:
            raise ValueError(f"未找到验收报告: {safe_report_id}")
        record = FieldAcceptanceReport(**rows[target_index])
        sources = _source_report_paths(record)
        json_payload = _strict_report_json(sources["json_path"], safe_report_id)
        _validate_json_paths(json_payload, rows[target_index])
        archive_dir = (
            sources["markdown_path"].parent
            / resolved_settings.archive_dir_name
            / safe_report_id
        )
        archived_at = _now_text()
        updated_row = _updated_row(
            rows[target_index],
            signature_status=None,
            signed_by=None,
            note=None,
            archived=True,
            archived_at=archived_at,
            archive_dir=archive_dir,
        )
        updated_json = _metadata_payload(json_payload, updated_row)
        rows[target_index] = updated_row
        token = uuid4().hex
        staged_archive = _transaction_path(archive_dir, resolved_settings, token)
        staged_index = _transaction_path(index_path, resolved_settings, token)
        staged_json = _transaction_path(sources["json_path"], resolved_settings, token)
        staging_paths = [staged_archive, staged_index, staged_json]
        try:
            staged_archive.mkdir(parents=True, exist_ok=False)
            _emit_progress(progress, 10, "正在复制验收报告归档文件")
            for offset, field_name in enumerate(("markdown_path", "html_path", "pdf_path"), start=1):
                source = sources[field_name]
                _copy_file(
                    source,
                    staged_archive / source.name,
                    chunk_bytes=resolved_settings.io_chunk_bytes,
                    should_cancel=should_cancel,
                )
                _emit_progress(progress, 10 + offset * 15, f"正在归档：{source.name}")
            _write_json(staged_archive / sources["json_path"].name, updated_json)
            staged_index.parent.mkdir(parents=True, exist_ok=True)
            staged_json.parent.mkdir(parents=True, exist_ok=True)
            _write_index(staged_index, payload, rows)
            _write_json(staged_json, updated_json)
            _check_cancelled(should_cancel)
            _emit_progress(progress, 80, "正在提交验收报告归档")
            ArtifactBundleTransaction(resolved_settings.retry).commit(
                [
                    ArtifactBundleItem(staged_archive, archive_dir),
                    ArtifactBundleItem(staged_json, sources["json_path"]),
                    ArtifactBundleItem(staged_index, index_path),
                ]
            )
        finally:
            _cleanup_staging_dirs(staging_paths, resolved_settings)
        _mark_ops_ledger_sync_pending_for_path(index_path)
    _emit_progress(progress, 100, "验收报告归档完成")
    return FieldAcceptanceReport(**updated_row)


__all__ = [
    "FieldAcceptanceReportDraft",
    "archive_field_acceptance_report_record",
    "load_field_acceptance_reports",
    "persist_field_acceptance_report",
    "update_field_acceptance_report_record",
]
