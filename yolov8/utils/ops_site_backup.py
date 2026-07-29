"""Site backup, verification, and restore helpers."""

from __future__ import annotations

import hmac
import zipfile
from uuid import uuid4

from yolov8.utils.common.artifact_bundle_transaction import (
    ArtifactBundleItem,
    ArtifactBundleTransaction,
)
from yolov8.utils.common.hashing import hash_file, hash_text
from yolov8.utils.common.interprocess_file_lock import interprocess_file_lock
from yolov8.utils.ops_feature_hub_compat import (
    Any,
    Path,
    SiteBackupPreview,
    SiteBackupRecord,
    _ALERT_TICKET_FILE,
    _CAMERA_POLICY_FILE,
    _DATASET_GOVERNANCE_FILE,
    _DATASET_SNAPSHOT_FILE,
    _MODEL_RELEASE_FILE,
    _SITE_BACKUP_INDEX_FILE,
    _SITE_RESTORE_FILE,
    _STABILITY_FILE,
    _TRAINING_SCHEDULE_FILE,
    _get_project_root,
    _mark_ops_ledger_sync_pending_for_path,
    _now_text,
    _ops_center_dir,
    _read_json,
    _read_list_payload,
    _write_json,
    asdict,
    datetime,
    json,
    shutil,
)
from yolov8.utils.ops_site_backup_config import SiteBackupSettings

__all__ = [
    "create_site_backup_package",
    "publish_staged_site_backup_package",
    "list_site_backup_records",
    "verify_site_backup_package",
    "preview_site_backup_restore",
    "restore_site_backup_package",
    "list_site_restore_events",
]

_COMPAT_NAMES = (
    "Any",
    "Path",
    "SiteBackupPreview",
    "SiteBackupRecord",
    "_ALERT_TICKET_FILE",
    "_CAMERA_POLICY_FILE",
    "_DATASET_GOVERNANCE_FILE",
    "_DATASET_SNAPSHOT_FILE",
    "_MODEL_RELEASE_FILE",
    "_SITE_BACKUP_INDEX_FILE",
    "_SITE_RESTORE_FILE",
    "_STABILITY_FILE",
    "_TRAINING_SCHEDULE_FILE",
    "_get_project_root",
    "_mark_ops_ledger_sync_pending_for_path",
    "_now_text",
    "_ops_center_dir",
    "_read_json",
    "_read_list_payload",
    "_write_json",
    "asdict",
    "datetime",
    "json",
    "shutil",
)

def _site_backup_index_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _SITE_BACKUP_INDEX_FILE

def _site_restore_history_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _SITE_RESTORE_FILE

_SUPPORTED_MANIFEST_HASH_ALGORITHMS = frozenset({"sha1", "sha256"})
_SUPPORTED_RESTORE_MODULES = frozenset({"config", "ops", "weights"})


def _resolve_from_root(root: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _cleanup_transaction_dir(transaction_dir: Path) -> None:
    if transaction_dir.exists():
        shutil.rmtree(transaction_dir)
    parent = transaction_dir.parent
    try:
        parent.rmdir()
    except OSError:
        pass


def _list_payload(
    destination: Path,
    key: str,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    payload = _read_json(destination, {})
    if not isinstance(payload, dict):
        payload = {}
    payload[key] = rows
    payload["updated_at"] = _now_text()
    return payload


def _write_backup_zip(
    backup_dir: Path,
    zip_path: Path,
    *,
    compression_level: int,
) -> None:
    with zipfile.ZipFile(
        zip_path,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=compression_level,
    ) as archive:
        for path in sorted(backup_dir.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(backup_dir).as_posix())


def _validate_backup_zip(backup_dir: Path, zip_path: Path) -> None:
    expected = sorted(
        path.relative_to(backup_dir).as_posix()
        for path in backup_dir.rglob("*")
        if path.is_file()
    )
    with zipfile.ZipFile(zip_path, mode="r") as archive:
        invalid = archive.testzip()
        actual = sorted(item.filename for item in archive.infolist() if not item.is_dir())
    if invalid is not None:
        raise ValueError(f"site backup ZIP contains a corrupt entry: {invalid}")
    if actual != expected:
        raise ValueError("site backup ZIP does not match the staged package")


def _hash_file(path: Path, algorithm: str = "sha256") -> str:
    return hash_file(
        path,
        algorithm,
        used_for_security=algorithm != "sha1",
    )


def _collect_backup_file_manifest(
    backup_dir: Path,
    algorithm: str = "sha256",
) -> list[dict[str, Any]]:
    files: list[dict[str, Any]] = []
    for path in sorted(backup_dir.rglob("*")):
        if not path.is_file() or path.name == "backup_manifest.json":
            continue
        rel_path = path.relative_to(backup_dir).as_posix()
        files.append(
            {
                "path": rel_path,
                "size": path.stat().st_size,
                algorithm: _hash_file(path, algorithm),
            }
        )
    return files


def _backup_signature(
    backup_id: str,
    files: list[dict[str, Any]],
    algorithm: str = "sha256",
) -> str:
    payload = json.dumps(files, ensure_ascii=False, sort_keys=True)
    return hash_text(
        f"{backup_id}|{payload}",
        algorithm,
        used_for_security=algorithm != "sha1",
    )


def _manifest_hash_algorithm(manifest: dict[str, Any], files: list[Any]) -> str:
    configured = str(manifest.get("hash_algorithm") or "").strip().lower()
    if configured:
        if configured not in _SUPPORTED_MANIFEST_HASH_ALGORITHMS:
            raise ValueError(f"不支持的备份哈希算法: {configured}")
        return configured
    for item in files:
        if isinstance(item, dict):
            if "sha256" in item:
                return "sha256"
            if "sha1" in item:
                return "sha1"
    raise ValueError("备份清单缺少可识别的哈希算法")

def create_site_backup_package(
    *,
    project_root: str | Path | None = None,
    include_weights: bool | None = None,
    note: str = "",
    output_root: str | Path | None = None,
    record_index: bool = True,
) -> SiteBackupRecord:
    root = _get_project_root(project_root)
    settings = SiteBackupSettings.from_config(root)
    backup_root = (
        _resolve_from_root(root, output_root)
        if output_root is not None
        else settings.backup_root
    )
    backup_root.mkdir(parents=True, exist_ok=True)
    backup_id = f"site_backup_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    transaction_dir = (
        backup_root / settings.backup_staging_dir_name / uuid4().hex
    )
    staged_backup_dir = transaction_dir / backup_id
    staged_zip_path = transaction_dir / f"{backup_id}.zip"
    final_backup_dir = backup_root / backup_id
    final_zip_path = backup_root / f"{backup_id}.zip"
    staged_backup_dir.mkdir(parents=True, exist_ok=False)
    include_weights = (
        settings.include_weights_default
        if include_weights is None
        else bool(include_weights)
    )

    try:
        copied_ops: list[str] = []
        config_src = root / "config.yaml"
        config_dst = staged_backup_dir / "config.yaml"
        if config_src.is_file():
            shutil.copy2(config_src, config_dst)

        ops_dir = _ops_center_dir(root)
        ops_dst = staged_backup_dir / "ops_center"
        ops_dst.mkdir(parents=True, exist_ok=True)
        for file_name in (
            _MODEL_RELEASE_FILE,
            _DATASET_SNAPSHOT_FILE,
            _TRAINING_SCHEDULE_FILE,
            _ALERT_TICKET_FILE,
            _CAMERA_POLICY_FILE,
            _STABILITY_FILE,
            _DATASET_GOVERNANCE_FILE,
        ):
            src = ops_dir / file_name
            if src.is_file():
                shutil.copy2(src, ops_dst / file_name)
                copied_ops.append(file_name)

        weights_src = root / "yolov8" / "weights"
        staged_weights_dir = staged_backup_dir / "weights"
        if include_weights and weights_src.is_dir():
            shutil.copytree(weights_src, staged_weights_dir)

        manifest = {
            "backup_id": backup_id,
            "created_at": _now_text(),
            "config_path": "config.yaml" if config_dst.is_file() else "",
            "weights_dir": "weights" if staged_weights_dir.is_dir() else "",
            "ops_files": copied_ops,
            "note": note,
            "hash_algorithm": "sha256",
        }
        files = _collect_backup_file_manifest(staged_backup_dir, "sha256")
        manifest["files"] = files
        manifest["file_count"] = len(files)
        manifest["total_bytes"] = sum(
            int(item.get("size", 0) or 0) for item in files
        )
        manifest["signature"] = _backup_signature(backup_id, files, "sha256")
        _write_json(staged_backup_dir / "backup_manifest.json", manifest)
        verification = verify_site_backup_package(staged_backup_dir)
        if not verification["ok"]:
            raise ValueError(
                "staged site backup verification failed: "
                + "; ".join(verification["issues"][:3])
            )
        _write_backup_zip(
            staged_backup_dir,
            staged_zip_path,
            compression_level=settings.compression_level,
        )
        _validate_backup_zip(staged_backup_dir, staged_zip_path)

        record = SiteBackupRecord(
            backup_id=backup_id,
            created_at=manifest["created_at"],
            backup_dir=str(final_backup_dir),
            zip_path=str(final_zip_path),
            config_path=(
                str(final_backup_dir / "config.yaml")
                if config_dst.is_file()
                else ""
            ),
            weights_dir=(
                str(final_backup_dir / "weights")
                if staged_weights_dir.is_dir()
                else ""
            ),
            ops_files=copied_ops,
            manifest_path=str(final_backup_dir / "backup_manifest.json"),
            signature=manifest["signature"],
            file_count=manifest["file_count"],
            total_bytes=manifest["total_bytes"],
            integrity_ok=True,
            note=note,
        )
        artifacts = [
            ArtifactBundleItem(staged_backup_dir, final_backup_dir),
            ArtifactBundleItem(staged_zip_path, final_zip_path),
        ]
        index_path = _site_backup_index_path(root)
        lock_path = backup_root / settings.lock_filename
        with interprocess_file_lock(
            lock_path,
            timeout_ms=settings.lock_timeout_ms,
            poll_ms=settings.lock_poll_ms,
        ):
            if record_index:
                rows = _read_list_payload(index_path, "backups")
                rows.insert(0, asdict(record))
                staged_index = transaction_dir / index_path.name
                _write_json(
                    staged_index,
                    _list_payload(
                        index_path,
                        "backups",
                        rows[: settings.max_backup_records],
                    ),
                )
                artifacts.append(ArtifactBundleItem(staged_index, index_path))
            ArtifactBundleTransaction(settings.retry).commit(artifacts)
        if record_index:
            _mark_ops_ledger_sync_pending_for_path(index_path)
        return record
    finally:
        _cleanup_transaction_dir(transaction_dir)


def publish_staged_site_backup_package(
    staged_record: SiteBackupRecord,
    *,
    project_root: str | Path | None = None,
) -> SiteBackupRecord:
    """Publish a verified staged package and its index entry as one transaction."""

    root = _get_project_root(project_root)
    settings = SiteBackupSettings.from_config(root)
    source_dir = Path(staged_record.backup_dir).expanduser().resolve(strict=True)
    source_zip = Path(staged_record.zip_path).expanduser().resolve(strict=True)
    backup_id = str(staged_record.backup_id or "").strip()
    if (
        not backup_id
        or Path(backup_id).name != backup_id
        or backup_id in {".", ".."}
        or source_dir.name != backup_id
        or source_zip.name != f"{backup_id}.zip"
    ):
        raise ValueError("staged site backup has an invalid backup identifier")
    verification = verify_site_backup_package(source_dir, project_root=root)
    if not verification["ok"]:
        raise ValueError(
            "staged site backup verification failed: "
            + "; ".join(verification["issues"][:3])
        )
    _validate_backup_zip(source_dir, source_zip)

    final_dir = settings.backup_root / backup_id
    final_zip = settings.backup_root / f"{backup_id}.zip"
    if final_dir.exists() or final_zip.exists():
        raise FileExistsError(f"site backup already exists: {backup_id}")
    published = SiteBackupRecord(
        backup_id=backup_id,
        created_at=staged_record.created_at,
        backup_dir=str(final_dir.resolve()),
        zip_path=str(final_zip.resolve()),
        config_path=(
            str((final_dir / "config.yaml").resolve())
            if (source_dir / "config.yaml").is_file()
            else ""
        ),
        weights_dir=(
            str((final_dir / "weights").resolve())
            if (source_dir / "weights").is_dir()
            else ""
        ),
        ops_files=list(staged_record.ops_files),
        manifest_path=str((final_dir / "backup_manifest.json").resolve()),
        signature=str(verification.get("signature") or ""),
        file_count=int(verification.get("file_count", 0) or 0),
        total_bytes=int(verification.get("total_bytes", 0) or 0),
        integrity_ok=True,
        note=staged_record.note,
    )
    index_path = _site_backup_index_path(root)
    staged_index = source_zip.parent / f".{index_path.name}.{uuid4().hex}.tmp"
    try:
        with interprocess_file_lock(
            settings.backup_root / settings.lock_filename,
            timeout_ms=settings.lock_timeout_ms,
            poll_ms=settings.lock_poll_ms,
        ):
            rows = _read_list_payload(index_path, "backups")
            rows.insert(0, asdict(published))
            _write_json(
                staged_index,
                _list_payload(
                    index_path,
                    "backups",
                    rows[: settings.max_backup_records],
                ),
            )

            def validate() -> None:
                result = verify_site_backup_package(final_dir, project_root=root)
                if not result["ok"]:
                    raise RuntimeError("published site backup failed verification")
                _validate_backup_zip(final_dir, final_zip)

            ArtifactBundleTransaction(settings.retry).commit(
                [
                    ArtifactBundleItem(source_dir, final_dir),
                    ArtifactBundleItem(source_zip, final_zip),
                    ArtifactBundleItem(staged_index, index_path),
                ],
                validate=validate,
            )
        _mark_ops_ledger_sync_pending_for_path(index_path)
        return published
    finally:
        staged_index.unlink(missing_ok=True)


def list_site_backup_records(
    *,
    project_root: str | Path | None = None,
) -> list[SiteBackupRecord]:
    records: list[SiteBackupRecord] = []
    for row in _read_list_payload(_site_backup_index_path(project_root), "backups"):
        if isinstance(row, dict):
            try:
                record = SiteBackupRecord(**row)
            except TypeError:
                continue
            if record.backup_id.startswith(".") or Path(record.backup_dir).name.startswith("."):
                continue
            records.append(record)
    return sorted(records, key=lambda item: item.created_at, reverse=True)

def verify_site_backup_package(
    backup_dir: str | Path,
    *,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    source = Path(backup_dir)
    if source.is_file() and source.suffix.lower() == ".zip":
        raise ValueError("请先解压站点备份 ZIP，再选择解压后的备份目录进行校验。")
    manifest = _read_json(source / "backup_manifest.json", {})
    issues: list[str] = []
    if not source.is_dir():
        issues.append("备份目录不存在。")
    if not manifest:
        issues.append("未找到 backup_manifest.json，无法执行签名校验。")
        return {"ok": False, "issues": issues, "signature": "", "file_count": 0, "total_bytes": 0}
    backup_id = str(manifest.get("backup_id") or source.name)
    expected_files = manifest.get("files")
    expected_signature = str(manifest.get("signature") or "")
    if not isinstance(expected_files, list) or not expected_signature:
        issues.append("该备份缺少文件级签名，无法安全验证；请重新创建备份。")
        return {
            "ok": False,
            "issues": issues,
            "signature": expected_signature,
            "file_count": int(manifest.get("file_count", 0) or 0),
            "total_bytes": int(manifest.get("total_bytes", 0) or 0),
        }
    try:
        hash_algorithm = _manifest_hash_algorithm(manifest, expected_files)
    except ValueError as exc:
        issues.append(str(exc))
        return {
            "ok": False,
            "issues": issues,
            "signature": expected_signature,
            "file_count": 0,
            "total_bytes": 0,
        }
    current_files = _collect_backup_file_manifest(source, hash_algorithm)
    current_signature = _backup_signature(
        backup_id,
        current_files,
        hash_algorithm,
    )
    expected_map = {str(item.get("path")): item for item in expected_files if isinstance(item, dict)}
    current_map = {str(item.get("path")): item for item in current_files}
    missing = sorted(set(expected_map) - set(current_map))
    extra = sorted(set(current_map) - set(expected_map))
    changed = sorted(
        path for path in set(expected_map) & set(current_map)
        if expected_map[path].get(hash_algorithm)
        != current_map[path].get(hash_algorithm)
    )
    signature_mismatch = not hmac.compare_digest(
        current_signature,
        expected_signature,
    )
    if signature_mismatch:
        issues.append("备份签名不匹配，可能被修改或拷贝不完整。")
    if missing:
        issues.append("缺失文件：" + "、".join(missing[:8]))
    if changed:
        issues.append("文件哈希变化：" + "、".join(changed[:8]))
    if extra:
        issues.append("存在未登记文件：" + "、".join(extra[:8]))
    integrity_failed = signature_mismatch or bool(missing or changed or extra)
    return {
        "ok": not integrity_failed,
        "issues": issues,
        "signature": expected_signature,
        "hash_algorithm": hash_algorithm,
        "file_count": len(current_files),
        "total_bytes": sum(int(item.get("size", 0) or 0) for item in current_files),
    }

def preview_site_backup_restore(
    backup_dir: str | Path,
    *,
    project_root: str | Path | None = None,
) -> SiteBackupPreview:
    source = Path(backup_dir)
    manifest = _read_json(source / "backup_manifest.json", {})
    verification = verify_site_backup_package(source, project_root=project_root)
    modules: list[str] = []
    items: list[str] = []
    if (source / "config.yaml").is_file():
        modules.append("config")
        items.append("配置文件 config.yaml")
    ops_files = sorted((source / "ops_center").glob("*.json")) if (source / "ops_center").is_dir() else []
    if ops_files:
        modules.append("ops")
        items.append(f"运维中心 JSON 文件 {len(ops_files)} 个")
    weight_files = (
        sorted(path for path in (source / "weights").rglob("*") if path.is_file())
        if (source / "weights").is_dir()
        else []
    )
    if weight_files:
        modules.append("weights")
        items.append(f"模型权重 {len(weight_files)} 个")
    return SiteBackupPreview(
        backup_id=str(manifest.get("backup_id") or source.name),
        backup_dir=str(source),
        signature=str(verification.get("signature", "")),
        integrity_ok=bool(verification.get("ok")),
        available_modules=modules,
        restorable_items=items,
        issues=list(verification.get("issues", [])),
    )

def restore_site_backup_package(
    backup_dir: str | Path,
    *,
    project_root: str | Path | None = None,
    restore_weights: bool = True,
    restore_modules: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    root = _get_project_root(project_root)
    settings = SiteBackupSettings.from_config(root)
    source = _resolve_from_root(root, backup_dir)
    if source.is_file() and source.suffix.lower() == ".zip":
        raise ValueError("请先解压站点备份 ZIP，再选择解压后的备份目录进行恢复。")
    preview = preview_site_backup_restore(source, project_root=root)
    if not preview.integrity_ok:
        raise ValueError("备份完整性校验未通过：" + "；".join(preview.issues[:3]))
    if restore_modules is None:
        module_set = {"config", "ops"}
        if restore_weights:
            module_set.add("weights")
    else:
        module_set = {str(item).strip().lower() for item in restore_modules}
        if not restore_weights:
            module_set.discard("weights")
    unknown_modules = module_set - _SUPPORTED_RESTORE_MODULES
    if unknown_modules:
        raise ValueError(
            "unsupported site restore modules: " + ", ".join(sorted(unknown_modules))
        )
    if not module_set:
        raise ValueError("at least one site restore module must be selected")
    unavailable_modules = module_set - set(preview.available_modules)
    if unavailable_modules:
        raise ValueError(
            "site backup does not contain selected modules: "
            + ", ".join(sorted(unavailable_modules))
        )
    manifest = _read_json(source / "backup_manifest.json", {})
    transaction_dir = settings.restore_staging_root / uuid4().hex
    transaction_dir.mkdir(parents=True, exist_ok=False)
    try:
        restored: list[str] = []
        artifacts: list[ArtifactBundleItem] = []
        if "config" in module_set:
            staged_config = transaction_dir / "config.yaml"
            shutil.copy2(source / "config.yaml", staged_config)
            artifacts.append(ArtifactBundleItem(staged_config, root / "config.yaml"))
            restored.append("config.yaml")

        if "ops" in module_set:
            ops_src = source / "ops_center"
            ops_dst = _ops_center_dir(root)
            for src in sorted(ops_src.glob("*.json")):
                staged_ops = transaction_dir / "ops_center" / src.name
                staged_ops.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, staged_ops)
                artifacts.append(ArtifactBundleItem(staged_ops, ops_dst / src.name))
                restored.append(f"ops_center/{src.name}")

        if "weights" in module_set:
            weights_src = source / "weights"
            weights_dst = root / "yolov8" / "weights"
            for src in sorted(weights_src.rglob("*")):
                if not src.is_file():
                    continue
                relative = src.relative_to(weights_src)
                staged_weight = transaction_dir / "weights" / relative
                staged_weight.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, staged_weight)
                artifacts.append(
                    ArtifactBundleItem(staged_weight, weights_dst / relative)
                )
            restored.append("yolov8/weights")

        result = {
            "backup_id": manifest.get("backup_id", source.name),
            "restored": restored,
            "restored_at": _now_text(),
            "modules": sorted(module_set),
            "signature": preview.signature,
        }
        history_path = _site_restore_history_path(root)
        lock_path = settings.backup_root / settings.lock_filename
        with interprocess_file_lock(
            lock_path,
            timeout_ms=settings.lock_timeout_ms,
            poll_ms=settings.lock_poll_ms,
        ):
            rows = _read_list_payload(history_path, "restores")
            rows.insert(0, result)
            staged_history = transaction_dir / history_path.name
            _write_json(
                staged_history,
                _list_payload(
                    history_path,
                    "restores",
                    rows[: settings.max_restore_records],
                ),
            )
            artifacts.append(ArtifactBundleItem(staged_history, history_path))
            ArtifactBundleTransaction(settings.retry).commit(artifacts)
        _mark_ops_ledger_sync_pending_for_path(history_path)
        return result
    finally:
        _cleanup_transaction_dir(transaction_dir)

def list_site_restore_events(
    *,
    project_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    return _read_list_payload(_site_restore_history_path(project_root), "restores")
