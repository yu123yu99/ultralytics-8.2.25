"""Site backup, verification, and restore helpers."""

from __future__ import annotations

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
    _now_text,
    _ops_center_dir,
    _read_json,
    _read_list_payload,
    _sha1_text,
    _write_json,
    _write_list_payload,
    asdict,
    datetime,
    hashlib,
    json,
    shutil,
)

__all__ = [
    "create_site_backup_package",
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
    "_now_text",
    "_ops_center_dir",
    "_read_json",
    "_read_list_payload",
    "_sha1_text",
    "_write_json",
    "_write_list_payload",
    "asdict",
    "datetime",
    "hashlib",
    "json",
    "shutil",
)

def _site_backup_index_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _SITE_BACKUP_INDEX_FILE

def _site_restore_history_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _SITE_RESTORE_FILE

def _hash_file(path: Path) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def _collect_backup_file_manifest(backup_dir: Path) -> list[dict[str, Any]]:
    files: list[dict[str, Any]] = []
    for path in sorted(backup_dir.rglob("*")):
        if not path.is_file() or path.name == "backup_manifest.json":
            continue
        rel_path = path.relative_to(backup_dir).as_posix()
        files.append(
            {
                "path": rel_path,
                "size": path.stat().st_size,
                "sha1": _hash_file(path),
            }
        )
    return files

def _backup_signature(backup_id: str, files: list[dict[str, Any]]) -> str:
    payload = json.dumps(files, ensure_ascii=False, sort_keys=True)
    return _sha1_text(f"{backup_id}|{payload}")

def create_site_backup_package(
    *,
    project_root: str | Path | None = None,
    include_weights: bool = True,
    note: str = "",
) -> SiteBackupRecord:
    root = _get_project_root(project_root)
    backup_root = root / "runs" / "site_backups"
    backup_root.mkdir(parents=True, exist_ok=True)
    backup_id = f"site_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    backup_dir = backup_root / backup_id
    backup_dir.mkdir(parents=True, exist_ok=True)

    copied_ops: list[str] = []
    config_src = root / "config.yaml"
    config_dst = backup_dir / "config.yaml"
    if config_src.is_file():
        shutil.copy2(config_src, config_dst)

    ops_dir = _ops_center_dir(root)
    ops_dst = backup_dir / "ops_center"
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

    weights_dst = ""
    weights_src = root / "yolov8" / "weights"
    if include_weights and weights_src.is_dir():
        weights_copy = backup_dir / "weights"
        shutil.copytree(weights_src, weights_copy, dirs_exist_ok=True)
        weights_dst = str(weights_copy)

    manifest = {
        "backup_id": backup_id,
        "created_at": _now_text(),
        "config_path": str(config_dst if config_dst.is_file() else ""),
        "weights_dir": weights_dst,
        "ops_files": copied_ops,
        "note": note,
    }
    files = _collect_backup_file_manifest(backup_dir)
    manifest["files"] = files
    manifest["file_count"] = len(files)
    manifest["total_bytes"] = sum(int(item.get("size", 0) or 0) for item in files)
    manifest["signature"] = _backup_signature(backup_id, files)
    _write_json(backup_dir / "backup_manifest.json", manifest)
    zip_path = shutil.make_archive(str(backup_dir), "zip", backup_dir)
    record = SiteBackupRecord(
        backup_id=backup_id,
        created_at=manifest["created_at"],
        backup_dir=str(backup_dir),
        zip_path=zip_path,
        config_path=manifest["config_path"],
        weights_dir=weights_dst,
        ops_files=copied_ops,
        manifest_path=str(backup_dir / "backup_manifest.json"),
        signature=manifest["signature"],
        file_count=manifest["file_count"],
        total_bytes=manifest["total_bytes"],
        integrity_ok=True,
        note=note,
    )
    rows = _read_list_payload(_site_backup_index_path(root), "backups")
    rows.insert(0, asdict(record))
    _write_list_payload(_site_backup_index_path(root), "backups", rows[:100])
    return record

def list_site_backup_records(
    *,
    project_root: str | Path | None = None,
) -> list[SiteBackupRecord]:
    records: list[SiteBackupRecord] = []
    for row in _read_list_payload(_site_backup_index_path(project_root), "backups"):
        if isinstance(row, dict):
            try:
                records.append(SiteBackupRecord(**row))
            except TypeError:
                continue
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
        issues.append("该备份来自旧版本，缺少文件级签名；可预览和恢复，但建议重新创建带签名的新备份。")
        return {
            "ok": True,
            "issues": issues,
            "signature": expected_signature,
            "file_count": int(manifest.get("file_count", 0) or 0),
            "total_bytes": int(manifest.get("total_bytes", 0) or 0),
        }
    current_files = _collect_backup_file_manifest(source)
    current_signature = _backup_signature(backup_id, current_files)
    expected_map = {str(item.get("path")): item for item in expected_files if isinstance(item, dict)}
    current_map = {str(item.get("path")): item for item in current_files}
    missing = sorted(set(expected_map) - set(current_map))
    extra = sorted(set(current_map) - set(expected_map))
    changed = sorted(
        path for path in set(expected_map) & set(current_map)
        if expected_map[path].get("sha1") != current_map[path].get("sha1")
    )
    if current_signature != expected_signature:
        issues.append("备份签名不匹配，可能被修改或拷贝不完整。")
    if missing:
        issues.append("缺失文件：" + "、".join(missing[:8]))
    if changed:
        issues.append("文件哈希变化：" + "、".join(changed[:8]))
    if extra:
        issues.append("存在未登记文件：" + "、".join(extra[:8]))
    return {
        "ok": not any("不匹配" in item or "缺失" in item or "变化" in item for item in issues),
        "issues": issues,
        "signature": expected_signature,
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
    weight_files = sorted((source / "weights").glob("*.pt")) if (source / "weights").is_dir() else []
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
    source = Path(backup_dir)
    if source.is_file() and source.suffix.lower() == ".zip":
        raise ValueError("请先解压站点备份 ZIP，再选择解压后的备份目录进行恢复。")
    preview = preview_site_backup_restore(source, project_root=root)
    if not preview.integrity_ok:
        raise ValueError("备份完整性校验未通过：" + "；".join(preview.issues[:3]))
    module_set = set(restore_modules or ("config", "ops", "weights"))
    manifest = _read_json(source / "backup_manifest.json", {})
    restored: list[str] = []
    if "config" in module_set and (source / "config.yaml").is_file():
        shutil.copy2(source / "config.yaml", root / "config.yaml")
        restored.append("config.yaml")
    ops_src = source / "ops_center"
    if "ops" in module_set and ops_src.is_dir():
        ops_dst = _ops_center_dir(root)
        ops_dst.mkdir(parents=True, exist_ok=True)
        for src in ops_src.glob("*.json"):
            shutil.copy2(src, ops_dst / src.name)
            restored.append(f"ops_center/{src.name}")
    weights_src = source / "weights"
    if "weights" in module_set and restore_weights and weights_src.is_dir():
        weights_dst = root / "yolov8" / "weights"
        shutil.copytree(weights_src, weights_dst, dirs_exist_ok=True)
        restored.append("yolov8/weights")
    result = {
        "backup_id": manifest.get("backup_id", source.name),
        "restored": restored,
        "restored_at": _now_text(),
        "modules": sorted(module_set),
        "signature": preview.signature,
    }
    rows = _read_list_payload(_site_restore_history_path(root), "restores")
    rows.insert(0, result)
    _write_list_payload(_site_restore_history_path(root), "restores", rows[:300])
    return result

def list_site_restore_events(
    *,
    project_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    return _read_list_payload(_site_restore_history_path(project_root), "restores")
