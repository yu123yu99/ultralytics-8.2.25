"""Transactional field-acceptance bundle construction and publication."""

from __future__ import annotations

import logging
import shutil
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from yolov8.utils.common.artifact_bundle_transaction import (
    ArtifactBundleItem,
    ArtifactBundleTransaction,
)
from yolov8.utils.common.interprocess_file_lock import interprocess_file_lock
from yolov8.utils.common.filesystem_retry import retry_filesystem_access_error
from yolov8.utils.ops_feature_hub_compat_common import _now_text, _write_json
from yolov8.utils.ops_feature_hub_records_core import (
    AcceptanceReportExportBundle,
    FieldAcceptanceReport,
)
from yolov8.utils.ops_field_acceptance_bundle_config import (
    FieldAcceptanceBundleSettings,
)

CancellationCheck = Callable[[], bool]
ProgressCallback = Callable[[int, str], None]
_REPORT_PATH_FIELDS = ("markdown_path", "html_path", "pdf_path", "json_path")
logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _CopyPlan:
    source: Path
    destination: Path


def _check_cancelled(should_cancel: CancellationCheck | None) -> None:
    if should_cancel is not None and should_cancel():
        raise InterruptedError("field-acceptance bundle export was cancelled")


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


def _resolve_output_dir(
    root: Path,
    output_dir: str | Path | None,
    settings: FieldAcceptanceBundleSettings,
) -> Path:
    if output_dir is None:
        return settings.output_dir
    path = Path(output_dir).expanduser()
    if not path.is_absolute():
        path = root / path
    return path.resolve()


def _new_bundle_id() -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return f"acceptance_bundle_{timestamp}_{uuid4().hex[:8]}"


def _prepare_copy_plans(
    records: Sequence[FieldAcceptanceReport],
    staged_bundle_dir: Path,
) -> tuple[list[_CopyPlan], list[dict]]:
    plans: list[_CopyPlan] = []
    payload_rows: list[dict] = []
    for record in records:
        report_id = _validate_report_id(record.report_id)
        record_dir = staged_bundle_dir / report_id
        payload = asdict(record)
        payload["archive_dir"] = ""
        copied_files: list[str] = []
        destinations: dict[str, Path] = {}
        for field_name in _REPORT_PATH_FIELDS:
            source_text = str(getattr(record, field_name, "") or "").strip()
            if not source_text:
                payload[field_name] = ""
                continue
            source = Path(source_text).expanduser().resolve()
            if not source.is_file():
                raise FileNotFoundError(
                    f"field-acceptance report file is missing: {source}"
                )
            destination = record_dir / source.name
            destination_key = destination.name.casefold()
            prior_source = destinations.get(destination_key)
            if prior_source is not None and prior_source != source:
                raise ValueError(
                    f"field-acceptance report files collide at {destination.name}"
                )
            relative_path = (Path(report_id) / destination.name).as_posix()
            if prior_source is None:
                destinations[destination_key] = source
                plans.append(_CopyPlan(source, destination))
                copied_files.append(relative_path)
            payload[field_name] = relative_path
        if not copied_files:
            raise ValueError(
                f"field-acceptance report has no exportable files: {report_id}"
            )
        payload["copied_files"] = copied_files
        payload_rows.append(payload)
    return plans, payload_rows


def _copy_plans(
    plans: Sequence[_CopyPlan],
    *,
    chunk_bytes: int,
    should_cancel: CancellationCheck | None,
    progress: ProgressCallback | None,
) -> None:
    total_bytes = max(sum(plan.source.stat().st_size for plan in plans), 1)
    copied_bytes = 0
    for plan in plans:
        _check_cancelled(should_cancel)
        plan.destination.parent.mkdir(parents=True, exist_ok=True)
        with plan.source.open("rb") as source_handle, plan.destination.open("xb") as target_handle:
            while True:
                _check_cancelled(should_cancel)
                chunk = source_handle.read(chunk_bytes)
                if not chunk:
                    break
                target_handle.write(chunk)
                copied_bytes += len(chunk)
                _emit_progress(
                    progress,
                    5 + int(50 * copied_bytes / total_bytes),
                    f"正在复制验收报告：{plan.source.name}",
                )
        shutil.copystat(plan.source, plan.destination)


def _write_manifest(
    staged_bundle_dir: Path,
    records: Sequence[FieldAcceptanceReport],
    payload_rows: list[dict],
) -> tuple[Path, Path]:
    markdown_path = staged_bundle_dir / "验收报告批量导出清单.md"
    json_path = staged_bundle_dir / "acceptance_bundle_manifest.json"
    lines = [
        "# 验收报告批量导出清单",
        "",
        f"- 导出时间：{_now_text()}",
        f"- 报告数量：{len(records)}",
        "",
        "## 报告明细",
        "",
    ]
    for record in records:
        lines.extend(
            [
                f"### {record.report_id}",
                "",
                f"- 生成时间：{record.generated_at}",
                f"- 摘要：{record.summary}",
                f"- 签字状态：{record.signature_status}",
                f"- 签字人：{record.signed_by or '-'}",
                f"- 归档状态：{'已归档' if record.archived else '未归档'}",
                "",
            ]
        )
    markdown_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    _write_json(
        json_path,
        {
            "exported_at": _now_text(),
            "report_count": len(records),
            "reports": payload_rows,
        },
    )
    return markdown_path, json_path


def _write_zip(
    staged_bundle_dir: Path,
    staged_zip_path: Path,
    *,
    compression_level: int,
    chunk_bytes: int,
    should_cancel: CancellationCheck | None,
    progress: ProgressCallback | None,
) -> None:
    files = sorted(path for path in staged_bundle_dir.rglob("*") if path.is_file())
    total_bytes = max(sum(path.stat().st_size for path in files), 1)
    archived_bytes = 0
    with zipfile.ZipFile(
        staged_zip_path,
        "x",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=compression_level,
    ) as archive:
        for path in files:
            _check_cancelled(should_cancel)
            archive_name = path.relative_to(staged_bundle_dir).as_posix()
            info = zipfile.ZipInfo.from_file(path, archive_name)
            info.compress_type = zipfile.ZIP_DEFLATED
            with path.open("rb") as source_handle, archive.open(info, "w") as target_handle:
                while True:
                    _check_cancelled(should_cancel)
                    chunk = source_handle.read(chunk_bytes)
                    if not chunk:
                        break
                    target_handle.write(chunk)
                    archived_bytes += len(chunk)
                    _emit_progress(
                        progress,
                        60 + int(30 * archived_bytes / total_bytes),
                        f"正在压缩验收报告：{archive_name}",
                    )
    with zipfile.ZipFile(staged_zip_path, "r") as archive:
        if archive.testzip() is not None:
            raise ValueError("field-acceptance bundle ZIP integrity check failed")


def _cleanup_transaction(
    transaction_dir: Path,
    settings: FieldAcceptanceBundleSettings,
) -> None:
    if transaction_dir.exists():
        try:
            retry_filesystem_access_error(
                lambda: shutil.rmtree(transaction_dir),
                settings.retry,
            )
        except OSError:
            logger.warning(
                "Unable to remove field-acceptance staging directory %s",
                transaction_dir,
                exc_info=True,
            )
            return
    try:
        transaction_dir.parent.rmdir()
    except OSError:
        pass


def publish_field_acceptance_bundle(
    records: Sequence[FieldAcceptanceReport],
    *,
    project_root: str | Path,
    output_dir: str | Path | None = None,
    should_cancel: CancellationCheck | None = None,
    progress: ProgressCallback | None = None,
    settings: FieldAcceptanceBundleSettings | None = None,
) -> AcceptanceReportExportBundle:
    """Build and atomically publish a portable directory/ZIP bundle."""
    root = Path(project_root).expanduser().resolve()
    resolved_settings = settings or FieldAcceptanceBundleSettings.from_config(root)
    if not records:
        raise ValueError("field-acceptance bundle requires at least one report")
    final_root = _resolve_output_dir(root, output_dir, resolved_settings)
    lock_path = final_root / resolved_settings.lock_filename
    _check_cancelled(should_cancel)
    with interprocess_file_lock(
        lock_path,
        timeout_ms=resolved_settings.lock_timeout_ms,
        poll_ms=resolved_settings.lock_poll_ms,
        should_cancel=should_cancel,
    ):
        _emit_progress(progress, 2, "正在准备验收报告导出")
        bundle_id = _new_bundle_id()
        transaction_dir = (
            final_root / resolved_settings.staging_dir_name / uuid4().hex
        )
        staged_bundle_dir = transaction_dir / bundle_id
        staged_zip_path = transaction_dir / f"{bundle_id}.zip"
        final_bundle_dir = final_root / bundle_id
        final_zip_path = final_root / f"{bundle_id}.zip"
        try:
            staged_bundle_dir.mkdir(parents=True, exist_ok=False)
            plans, payload_rows = _prepare_copy_plans(records, staged_bundle_dir)
            _copy_plans(
                plans,
                chunk_bytes=resolved_settings.io_chunk_bytes,
                should_cancel=should_cancel,
                progress=progress,
            )
            staged_manifest, _ = _write_manifest(
                staged_bundle_dir,
                records,
                payload_rows,
            )
            _emit_progress(progress, 60, "正在生成验收报告压缩包")
            _write_zip(
                staged_bundle_dir,
                staged_zip_path,
                compression_level=resolved_settings.compression_level,
                chunk_bytes=resolved_settings.io_chunk_bytes,
                should_cancel=should_cancel,
                progress=progress,
            )
            _check_cancelled(should_cancel)
            ArtifactBundleTransaction(resolved_settings.retry).commit(
                [
                    ArtifactBundleItem(staged_bundle_dir, final_bundle_dir),
                    ArtifactBundleItem(staged_zip_path, final_zip_path),
                ]
            )
        finally:
            _cleanup_transaction(transaction_dir, resolved_settings)
    _emit_progress(progress, 100, "验收报告批量导出完成")
    return AcceptanceReportExportBundle(
        bundle_dir=str(final_bundle_dir),
        manifest_path=str(final_bundle_dir / staged_manifest.name),
        zip_path=str(final_zip_path),
        report_count=len(records),
    )


__all__ = ["publish_field_acceptance_bundle"]
