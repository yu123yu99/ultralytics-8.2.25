"""Transactional repository for operation-gate reports and their index."""

from __future__ import annotations

import logging
import json
import shutil
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from yolov8.utils.common.artifact_bundle_transaction import (
    ArtifactBundleItem,
    ArtifactBundleTransaction,
)
from yolov8.utils.common.interprocess_file_lock import interprocess_file_lock
from yolov8.utils.ops_feature_hub_compat_common import _now_text, _write_json
from yolov8.utils.ops_feature_hub_compat_paths import _gate_check_index_path
from yolov8.utils.ops_feature_hub_compat_state import (
    _mark_ops_ledger_sync_pending_for_path,
)
from yolov8.utils.ops_feature_hub_records_core import GateCheckResult
from yolov8.utils.ops_operation_gate_config import OperationGateSettings

logger = logging.getLogger(__name__)


def _new_check_id(action_type: str) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return f"gate_{action_type}_{timestamp}_{uuid4().hex[:8]}"


def _index_payload(
    index_path: Path,
    result: GateCheckResult,
    *,
    max_records: int,
) -> tuple[dict, list[dict]]:
    if index_path.is_file():
        try:
            payload = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"operation-gate index is unreadable: {index_path}") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"operation-gate index must contain an object: {index_path}")
    else:
        payload = {}
    existing = payload.get("checks", [])
    if not isinstance(existing, list) or not all(isinstance(row, dict) for row in existing):
        raise ValueError(f"operation-gate index has invalid checks: {index_path}")
    rows = [asdict(result), *existing]
    payload["checks"] = rows[:max_records]
    payload["updated_at"] = _now_text()
    return payload, rows[max_records:]


def _evicted_report_paths(
    evicted_rows: list[dict],
    kept_rows: list[dict],
    *,
    report_dir: Path,
) -> list[Path]:
    managed_dir = report_dir.resolve()
    kept_paths = {
        str(Path(str(row.get("report_path", ""))).expanduser().resolve()).casefold()
        for row in kept_rows
        if str(row.get("report_path", "")).strip()
    }
    evicted: dict[str, Path] = {}
    for row in evicted_rows:
        text = str(row.get("report_path", "")).strip()
        if not text:
            continue
        candidate = Path(text).expanduser().resolve()
        key = str(candidate).casefold()
        if (
            candidate.parent == managed_dir
            and candidate.suffix.casefold() == ".md"
            and candidate.name.startswith("gate_")
            and key not in kept_paths
        ):
            evicted[key] = candidate
    return list(evicted.values())


def _cleanup_staging_dirs(transaction_dirs: set[Path]) -> None:
    for transaction_dir in transaction_dirs:
        staging_root = transaction_dir.parent
        try:
            if transaction_dir.exists():
                shutil.rmtree(transaction_dir)
        except FileNotFoundError:
            continue
        except OSError:
            logger.warning(
                "Unable to remove operation-gate staging directory %s",
                transaction_dir,
                exc_info=True,
            )
            continue
        try:
            staging_root.rmdir()
        except OSError:
            pass


def persist_operation_gate_check(
    *,
    project_root: str | Path,
    action_type: str,
    checked_at: str,
    allowed: bool,
    summary: str,
    report_content: str,
    issues: list[str],
    suggestions: list[str],
    settings: OperationGateSettings | None = None,
) -> GateCheckResult:
    """Publish one report and its index row as a single locked transaction."""
    root = Path(project_root).expanduser().resolve()
    resolved_settings = settings or OperationGateSettings.from_config(root)
    index_path = _gate_check_index_path(root)
    lock_path = index_path.parent / resolved_settings.lock_filename

    with interprocess_file_lock(
        lock_path,
        timeout_ms=resolved_settings.lock_timeout_ms,
        poll_ms=resolved_settings.lock_poll_ms,
    ):
        check_id = _new_check_id(action_type)
        report_path = resolved_settings.report_dir / f"{check_id}.md"
        result = GateCheckResult(
            check_id=check_id,
            action_type=action_type,
            checked_at=checked_at,
            allowed=allowed,
            summary=summary,
            report_path=str(report_path),
            issues=list(issues),
            suggestions=list(suggestions),
        )

        transaction_token = uuid4().hex
        report_transaction_dir = (
            resolved_settings.report_dir
            / resolved_settings.staging_dir_name
            / transaction_token
        )
        index_transaction_dir = (
            index_path.parent
            / resolved_settings.staging_dir_name
            / transaction_token
        )
        staged_report = report_transaction_dir / report_path.name
        staged_index = index_transaction_dir / index_path.name
        transaction_dirs = {report_transaction_dir, index_transaction_dir}
        try:
            staged_report.parent.mkdir(parents=True, exist_ok=True)
            staged_index.parent.mkdir(parents=True, exist_ok=True)
            staged_report.write_text(report_content, encoding="utf-8")
            index_payload, evicted_rows = _index_payload(
                index_path,
                result,
                max_records=resolved_settings.max_records,
            )
            _write_json(
                staged_index,
                index_payload,
            )
            retired_reports = _evicted_report_paths(
                evicted_rows,
                index_payload["checks"],
                report_dir=resolved_settings.report_dir,
            )
            ArtifactBundleTransaction(resolved_settings.retry).commit(
                [
                    ArtifactBundleItem(staged_report, report_path),
                    ArtifactBundleItem(staged_index, index_path),
                    *(ArtifactBundleItem(None, path) for path in retired_reports),
                ]
            )
        finally:
            _cleanup_staging_dirs(transaction_dirs)
        _mark_ops_ledger_sync_pending_for_path(index_path)

    return result


__all__ = ["persist_operation_gate_check"]
