"""Offline diagnostic package helpers for ops feature hub compatibility."""

from __future__ import annotations

import re

from yolov8.utils.ops_feature_hub_compat import (
    Any,
    DiagnosticShareAuditRecord,
    OfflineDiagnosticPackage,
    Path,
    ProtectedDiagnosticPackage,
    _ALERT_TICKET_FILE,
    _CAMERA_POLICY_FILE,
    _DATASET_SNAPSHOT_FILE,
    _FIELD_INSPECTION_TASK_FILE,
    _LOG_ANOMALY_FILE,
    _MODEL_RELEASE_FILE,
    _OPS_CORRELATION_FILE,
    _PRODUCTION_AUDIT_FILE,
    _RUNTIME_GUARD_EVENT_FILE,
    _SENSITIVE_TEXT_EXTS,
    _SITE_BACKUP_INDEX_FILE,
    _STABILITY_FILE,
    _STABILITY_REPORT_FILE,
    _STABILITY_SAMPLE_FILE,
    _diagnostic_share_audit_path,
    _discover_log_paths,
    _get_project_root,
    _hash_file,
    _list_records_from_index,
    _now_text,
    _offline_diagnostic_index_path,
    _ops_center_dir,
    _protected_diagnostic_index_path,
    _read_json,
    _read_list_payload,
    _redact_sensitive_text,
    _sha1_text,
    _write_json,
    _write_list_payload,
    asdict,
    base64,
    classify_log_anomalies,
    datetime,
    export_production_audit_report,
    hashlib,
    hmac,
    list_unified_models,
    secrets,
    shutil,
)

__all__ = [
    "list_offline_diagnostic_packages",
    "create_offline_diagnostic_package",
    "create_sanitized_diagnostic_package",
    "list_protected_diagnostic_packages",
    "list_diagnostic_share_audit_records",
    "create_encrypted_diagnostic_package",
    "create_professional_encrypted_diagnostic_package",
    "verify_encrypted_diagnostic_access",
    "extract_encrypted_diagnostic_package",
]

_COMPAT_NAMES = (
    "Any",
    "DiagnosticShareAuditRecord",
    "OfflineDiagnosticPackage",
    "Path",
    "ProtectedDiagnosticPackage",
    "_ALERT_TICKET_FILE",
    "_CAMERA_POLICY_FILE",
    "_DATASET_SNAPSHOT_FILE",
    "_FIELD_INSPECTION_TASK_FILE",
    "_LOG_ANOMALY_FILE",
    "_MODEL_RELEASE_FILE",
    "_OPS_CORRELATION_FILE",
    "_PRODUCTION_AUDIT_FILE",
    "_RUNTIME_GUARD_EVENT_FILE",
    "_SENSITIVE_TEXT_EXTS",
    "_SITE_BACKUP_INDEX_FILE",
    "_STABILITY_FILE",
    "_STABILITY_REPORT_FILE",
    "_STABILITY_SAMPLE_FILE",
    "_diagnostic_share_audit_path",
    "_discover_log_paths",
    "_get_project_root",
    "_hash_file",
    "_list_records_from_index",
    "_now_text",
    "_offline_diagnostic_index_path",
    "_ops_center_dir",
    "_protected_diagnostic_index_path",
    "_read_json",
    "_read_list_payload",
    "_redact_sensitive_text",
    "_sha1_text",
    "_write_json",
    "_write_list_payload",
    "asdict",
    "base64",
    "classify_log_anomalies",
    "datetime",
    "export_production_audit_report",
    "hashlib",
    "hmac",
    "list_unified_models",
    "secrets",
    "shutil",
)

def _copy_file_into_package(source: Path, package_dir: Path, relative_dir: str, included: list[str]) -> None:
    if not source.is_file():
        return
    destination = package_dir / relative_dir / source.name
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    relative_path = str(destination.relative_to(package_dir)).replace("\\", "/")
    if relative_path not in included:
        included.append(relative_path)

def _replace_and_count(text: str, pattern: re.Pattern, replacement) -> tuple[str, int]:
    count = 0

    def _repl(match):
        nonlocal count
        count += 1
        return replacement(match) if callable(replacement) else replacement

    return pattern.sub(_repl, text), count

def _redact_package_text_files(package_dir: Path, project_root: Path) -> int:
    redaction_count = 0
    for path in package_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in _SENSITIVE_TEXT_EXTS:
            continue
        if path.stat().st_size > 5 * 1024 * 1024:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
            redacted, count = _redact_sensitive_text(text, project_root=project_root)
            if count:
                path.write_text(redacted, encoding="utf-8")
                redaction_count += count
        except Exception as exc:
            raise RuntimeError(f"Failed to redact diagnostic file: {path}") from exc
    return redaction_count

def _dataclass_list_payload(records: list[Any]) -> list[dict[str, Any]]:
    payload = []
    for item in records:
        try:
            payload.append(asdict(item))
        except TypeError:
            payload.append(dict(getattr(item, "__dict__", {})))
    return payload

def list_offline_diagnostic_packages(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OfflineDiagnosticPackage]:
    """读取离线诊断包记录。"""

    records = _list_records_from_index(
        _offline_diagnostic_index_path(project_root),
        "packages",
        OfflineDiagnosticPackage,
    )
    records = sorted(records, key=lambda item: item.created_at, reverse=True)
    return records[:limit] if limit else records

def create_offline_diagnostic_package(
    *,
    project_root: str | Path | None = None,
    note: str = "",
    include_logs: bool = True,
    redact_sensitive: bool = True,
    share_note: str = "",
) -> OfflineDiagnosticPackage:
    """一键打包配置、健康检查、运行守护报告、最近日志和模型库状态。"""

    root = _get_project_root(project_root)
    created_at = _now_text()
    package_id = f"offline_diagnostic_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    package_root = _ops_center_dir(root) / "offline_diagnostic_packages"
    package_dir = package_root / package_id
    package_dir.mkdir(parents=True, exist_ok=True)
    included: list[str] = []
    package_errors: list[str] = []
    issue_count = 0

    _copy_file_into_package(root / "config.yaml", package_dir, "config", included)

    try:
        from yolov8.utils.health_check.checks import collect_project_health
        from yolov8.utils.health_check.check_models import summarize_results

        health_results = collect_project_health(root)
        health_summary = summarize_results(health_results)
        issue_count += int(health_summary.get("fail", 0) or 0) + int(health_summary.get("warn", 0) or 0)
        health_payload = {
            "summary": health_summary,
            "items": [
                {
                    "name": getattr(item, "name", ""),
                    "status": getattr(item, "status", ""),
                    "detail": getattr(item, "detail", ""),
                    "suggestion": getattr(item, "suggestion", ""),
                }
                for item in health_results
            ],
        }
    except Exception as exc:
        health_payload = {"summary": {"fail": 0, "warn": 1}, "items": [{"name": "健康检查", "status": "warn", "detail": str(exc)}]}
        issue_count += 1
    health_path = package_dir / "health" / "project_health.json"
    _write_json(health_path, health_payload)
    included.append(str(health_path.relative_to(package_dir)).replace("\\", "/"))

    model_state_path = package_dir / "model_library" / "model_library_state.json"
    _write_json(model_state_path, {"models": _dataclass_list_payload(list_unified_models(project_root=root))})
    included.append(str(model_state_path.relative_to(package_dir)).replace("\\", "/"))

    try:
        audit = export_production_audit_report(project_root=root)
        _copy_file_into_package(Path(audit.markdown_path), package_dir, "reports", included)
        _copy_file_into_package(Path(audit.json_path), package_dir, "reports", included)
    except Exception as exc:
        package_errors.append(f"生产审计报告生成失败：{exc}")
        issue_count += 1

    try:
        log_report = classify_log_anomalies(project_root=root)
        issue_count += sum(int(bucket.get("count", 0) or 0) for bucket in log_report.categories.values())
        _copy_file_into_package(Path(log_report.markdown_path), package_dir, "reports", included)
        _copy_file_into_package(Path(log_report.json_path), package_dir, "reports", included)
    except Exception as exc:
        package_errors.append(f"日志异常归类失败：{exc}")
        issue_count += 1

    # 报告生成后再复制索引，确保离线包包含本次刚生成的审计/日志记录。
    ops_dir = _ops_center_dir(root)
    for file_name in (
        _MODEL_RELEASE_FILE,
        _DATASET_SNAPSHOT_FILE,
        _ALERT_TICKET_FILE,
        _CAMERA_POLICY_FILE,
        _STABILITY_FILE,
        _STABILITY_SAMPLE_FILE,
        _STABILITY_REPORT_FILE,
        _SITE_BACKUP_INDEX_FILE,
        _PRODUCTION_AUDIT_FILE,
        _RUNTIME_GUARD_EVENT_FILE,
        _OPS_CORRELATION_FILE,
        _FIELD_INSPECTION_TASK_FILE,
        _LOG_ANOMALY_FILE,
    ):
        _copy_file_into_package(ops_dir / file_name, package_dir, "ops_index", included)

    if include_logs:
        for log_path in _discover_log_paths(root)[:10]:
            _copy_file_into_package(log_path, package_dir, "recent_logs", included)

    redaction_count = _redact_package_text_files(package_dir, root) if redact_sensitive else 0
    display_note = str(note or "")
    display_share_note = str(share_note or "")
    display_package_errors = list(package_errors)
    if redact_sensitive:
        display_note, count = _redact_sensitive_text(display_note, project_root=root)
        redaction_count += count
        display_share_note, count = _redact_sensitive_text(display_share_note, project_root=root)
        redaction_count += count
        display_package_errors = []
        for item in package_errors:
            redacted_item, count = _redact_sensitive_text(str(item), project_root=root)
            redaction_count += count
            display_package_errors.append(redacted_item)
    redaction_report_path = package_dir / "redaction_report.json"
    _write_json(
        redaction_report_path,
        {
            "redaction_enabled": redact_sensitive,
            "redaction_count": redaction_count,
            "rules": [
                "本机绝对路径",
                "项目根目录",
                "账号/密码/Token/Webhook/API Key",
                "邮箱地址",
                "IP 地址",
                "外部 URL",
            ],
        },
    )
    included.append(str(redaction_report_path.relative_to(package_dir)).replace("\\", "/"))

    summary_path = package_dir / "离线诊断摘要.md"
    lines = [
        "# 离线诊断包摘要",
        "",
        f"- 生成时间：{created_at}",
        f"- 诊断包编号：{package_id}",
        f"- 备注：{display_note or '-'}",
        f"- 分享说明：{display_share_note or '-'}",
        f"- 纳入文件数：{len(included)}",
        f"- 初步问题数：{issue_count}",
        f"- 脱敏状态：{'已启用' if redact_sensitive else '未启用'}",
        f"- 脱敏替换次数：{redaction_count}",
        "",
        "## 使用说明",
        "- 将整个 ZIP 包发给协助排查人员即可，不需要对方直接访问现场机器。",
        "- 优先查看 health/project_health.json、reports 目录和 recent_logs 目录。",
        "- 如涉及模型效果，请同时查看 ops_index 中的模型发布、数据集快照和运行守护记录。",
        "- 分享给第三方前建议优先使用脱敏版诊断包，避免泄露本机路径、账号和推送地址。",
    ]
    if display_package_errors:
        lines.extend(["", "## 打包提醒"])
        lines.extend(f"- {item}" for item in display_package_errors)
    summary_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    included.append(str(summary_path.relative_to(package_dir)).replace("\\", "/"))

    manifest_path = package_dir / "manifest.json"
    manifest = {
        "package_id": package_id,
        "created_at": created_at,
        "project_root": "<项目根目录>" if redact_sensitive else str(root),
        "note": display_note,
        "share_note": display_share_note,
        "included_files": included,
        "issue_count": issue_count,
        "package_errors": display_package_errors,
        "redaction_enabled": redact_sensitive,
        "redaction_count": redaction_count,
    }
    _write_json(manifest_path, manifest)
    included.append(str(manifest_path.relative_to(package_dir)).replace("\\", "/"))

    zip_path = shutil.make_archive(str(package_dir), "zip", package_dir)
    record = OfflineDiagnosticPackage(
        package_id=package_id,
        created_at=created_at,
        package_dir=str(package_dir),
        zip_path=zip_path,
        manifest_path=str(manifest_path),
        summary_path=str(summary_path),
        included_files=included,
        issue_count=issue_count,
        redaction_enabled=redact_sensitive,
        redaction_count=redaction_count,
        share_note=display_share_note,
    )
    rows = _read_list_payload(_offline_diagnostic_index_path(root), "packages")
    rows.insert(0, asdict(record))
    _write_list_payload(_offline_diagnostic_index_path(root), "packages", rows[:200])
    return record

def create_sanitized_diagnostic_package(
    *,
    project_root: str | Path | None = None,
    note: str = "远程协助脱敏分享版",
    include_logs: bool = True,
    share_note: str = "已自动隐藏本机路径、账号、Webhook、邮箱、IP 和外部 URL。",
) -> OfflineDiagnosticPackage:
    """生成适合外发的脱敏诊断包。"""

    return create_offline_diagnostic_package(
        project_root=project_root,
        note=note,
        include_logs=include_logs,
        redact_sensitive=True,
        share_note=share_note,
    )

def _generate_access_code() -> str:
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    groups = ["".join(secrets.choice(alphabet) for _ in range(4)) for _ in range(3)]
    return "-".join(groups)

def _b64encode(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")

def _b64decode(text: str) -> bytes:
    return base64.b64decode(str(text or "").encode("ascii"))

def _derive_diagnostic_key(access_code: str, salt: bytes, iterations: int) -> bytes:
    return hashlib.pbkdf2_hmac(
        "sha256",
        str(access_code or "").encode("utf-8"),
        salt,
        max(int(iterations or 200_000), 10_000),
        dklen=32,
    )

def _xor_with_keystream(data: bytes, key: bytes, nonce: bytes) -> bytes:
    output = bytearray()
    counter = 0
    for offset in range(0, len(data), 32):
        block = hashlib.sha256(key + nonce + counter.to_bytes(8, "big")).digest()
        chunk = data[offset : offset + 32]
        output.extend(byte ^ block[index] for index, byte in enumerate(chunk))
        counter += 1
    return bytes(output)

def list_protected_diagnostic_packages(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[ProtectedDiagnosticPackage]:
    """读取访问码保护诊断包记录。"""

    records = _list_records_from_index(_protected_diagnostic_index_path(project_root), "packages", ProtectedDiagnosticPackage)
    records = sorted(records, key=lambda item: item.created_at, reverse=True)
    return records[:limit] if limit else records

def list_diagnostic_share_audit_records(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[DiagnosticShareAuditRecord]:
    """读取诊断包分享审计记录。"""

    records = _list_records_from_index(
        _diagnostic_share_audit_path(project_root),
        "records",
        DiagnosticShareAuditRecord,
    )
    records = sorted(records, key=lambda item: item.created_at, reverse=True)
    return records[:limit] if limit else records

def _record_diagnostic_share_audit(
    *,
    project_root: str | Path | None,
    package_id: str,
    protected_path: str | Path,
    packaging_format: str,
    checksum_sha256: str,
    share_note: str,
    access_code_hint: str,
    manifest_path: str | Path,
) -> DiagnosticShareAuditRecord:
    root = _get_project_root(project_root)
    audit_id = f"audit_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{_sha1_text(str(protected_path))[:6]}"
    record = DiagnosticShareAuditRecord(
        audit_id=audit_id,
        created_at=_now_text(),
        package_id=package_id,
        protected_path=str(protected_path),
        packaging_format=packaging_format,
        checksum_sha256=checksum_sha256,
        share_note=share_note,
        access_code_hint=access_code_hint,
        manifest_path=str(manifest_path),
    )
    rows = _read_list_payload(_diagnostic_share_audit_path(root), "records")
    rows.insert(0, asdict(record))
    _write_list_payload(_diagnostic_share_audit_path(root), "records", rows[:300])
    return record

def _append_protected_diagnostic_record(
    root: Path,
    record: ProtectedDiagnosticPackage,
) -> ProtectedDiagnosticPackage:
    row = asdict(record)
    row["access_code"] = ""
    rows = _read_list_payload(_protected_diagnostic_index_path(root), "packages")
    rows.insert(0, row)
    _write_list_payload(_protected_diagnostic_index_path(root), "packages", rows[:200])
    return record

def _require_py7zr():
    try:
        import py7zr
    except Exception as exc:
        raise RuntimeError("当前环境未安装 py7zr，无法生成标准 7z AES 加密诊断包。") from exc
    return py7zr

def create_encrypted_diagnostic_package(
    *,
    project_root: str | Path | None = None,
    access_code: str = "",
    note: str = "访问码保护诊断包",
    include_logs: bool = True,
    share_note: str = "该诊断包已启用访问码保护，请通过单独渠道发送访问码。",
) -> ProtectedDiagnosticPackage:
    """生成带访问码保护的脱敏诊断包，便于远程协助安全分享。"""

    root = _get_project_root(project_root)
    source_package = create_sanitized_diagnostic_package(
        project_root=root,
        note=note,
        include_logs=include_logs,
        share_note=share_note,
    )
    source_zip = Path(source_package.zip_path)
    if not source_zip.is_file():
        raise FileNotFoundError(f"诊断包 ZIP 不存在：{source_zip}")

    created_at = _now_text()
    protected_id = f"protected_{source_package.package_id}"
    code = str(access_code or "").strip() or _generate_access_code()
    salt = secrets.token_bytes(16)
    nonce = secrets.token_bytes(16)
    iterations = 200_000
    key = _derive_diagnostic_key(code, salt, iterations)
    plain = source_zip.read_bytes()
    cipher = _xor_with_keystream(plain, key, nonce)
    source_name = source_zip.name
    aad = f"{protected_id}|{source_name}|{created_at}".encode("utf-8")
    tag = hmac.new(key, aad + nonce + cipher, hashlib.sha256).digest()
    protected_path = source_zip.with_suffix(".diagpkg")
    payload = {
        "format": "yolo-diagnostic-protected-v1",
        "package_id": protected_id,
        "source_package_id": source_package.package_id,
        "created_at": created_at,
        "source_name": source_name,
        "algorithm": "PBKDF2-SHA256 + HMAC-SHA256 + 访问码流式保护",
        "iterations": iterations,
        "salt": _b64encode(salt),
        "nonce": _b64encode(nonce),
        "hmac": _b64encode(tag),
        "ciphertext": _b64encode(cipher),
    }
    _write_json(protected_path, payload)

    access_code_hash = hashlib.sha256(salt + code.encode("utf-8")).hexdigest()
    manifest_path = Path(source_package.package_dir) / "访问码保护说明.json"
    _write_json(
        manifest_path,
        {
            "package_id": protected_id,
            "created_at": created_at,
            "protected_path": str(protected_path),
            "source_package_id": source_package.package_id,
            "source_zip_path": str(source_zip),
            "access_code_hint": f"访问码末尾：{code[-4:]}",
            "access_code_hash": access_code_hash,
            "encryption_method": payload["algorithm"],
            "notice": "请通过电话、短信或企业微信私聊等独立渠道发送访问码，不要和诊断包放在同一条消息里。",
        },
    )
    checksum_sha256 = _hash_file(protected_path)
    audit_record = _record_diagnostic_share_audit(
        project_root=root,
        package_id=protected_id,
        protected_path=protected_path,
        packaging_format="diagpkg",
        checksum_sha256=checksum_sha256,
        share_note=share_note,
        access_code_hint=f"访问码末尾：{code[-4:]}",
        manifest_path=manifest_path,
    )
    record = ProtectedDiagnosticPackage(
        package_id=protected_id,
        created_at=created_at,
        source_package_id=source_package.package_id,
        protected_path=str(protected_path),
        manifest_path=str(manifest_path),
        source_zip_path=str(source_zip),
        encryption_method=payload["algorithm"],
        access_code_hint=f"访问码末尾：{code[-4:]}",
        access_code_hash=access_code_hash,
        size_bytes=protected_path.stat().st_size if protected_path.is_file() else 0,
        redaction_enabled=source_package.redaction_enabled,
        access_code=code,
        packaging_format="diagpkg",
        checksum_sha256=checksum_sha256,
        share_audit_id=audit_record.audit_id,
        share_audit_path=str(_diagnostic_share_audit_path(root)),
    )
    return _append_protected_diagnostic_record(root, record)

def create_professional_encrypted_diagnostic_package(
    *,
    project_root: str | Path | None = None,
    access_code: str = "",
    note: str = "专业加密诊断包",
    include_logs: bool = True,
    share_note: str = "该诊断包采用标准 7z AES-256 加密，请通过独立渠道发送访问码。",
) -> ProtectedDiagnosticPackage:
    """生成标准 7z AES-256 加密诊断包，并写入校验值与分享审计。"""

    py7zr = _require_py7zr()
    root = _get_project_root(project_root)
    source_package = create_sanitized_diagnostic_package(
        project_root=root,
        note=note,
        include_logs=include_logs,
        share_note=share_note,
    )
    source_zip = Path(source_package.zip_path)
    if not source_zip.is_file():
        raise FileNotFoundError(f"诊断包 ZIP 不存在：{source_zip}")

    created_at = _now_text()
    code = str(access_code or "").strip() or _generate_access_code()
    protected_id = f"aes7z_{source_package.package_id}"
    protected_path = source_zip.with_suffix(".7z")
    with py7zr.SevenZipFile(protected_path, mode="w", password=code) as archive:
        archive.write(source_zip, arcname=source_zip.name)

    checksum_sha256 = _hash_file(protected_path)
    access_code_hash = hashlib.sha256(f"{protected_id}|{code}".encode("utf-8")).hexdigest()
    manifest_path = Path(source_package.package_dir) / "专业加密分享说明.json"
    _write_json(
        manifest_path,
        {
            "package_id": protected_id,
            "created_at": created_at,
            "protected_path": str(protected_path),
            "source_package_id": source_package.package_id,
            "source_zip_path": str(source_zip),
            "access_code_hint": f"访问码末尾：{code[-4:]}",
            "access_code_hash": access_code_hash,
            "encryption_method": "7z AES-256",
            "checksum_sha256": checksum_sha256,
            "share_note": share_note,
            "notice": "建议把 7z 文件与访问码通过不同渠道发送，并在导入前先校验 SHA256。",
        },
    )
    audit_record = _record_diagnostic_share_audit(
        project_root=root,
        package_id=protected_id,
        protected_path=protected_path,
        packaging_format="7z AES-256",
        checksum_sha256=checksum_sha256,
        share_note=share_note,
        access_code_hint=f"访问码末尾：{code[-4:]}",
        manifest_path=manifest_path,
    )
    record = ProtectedDiagnosticPackage(
        package_id=protected_id,
        created_at=created_at,
        source_package_id=source_package.package_id,
        protected_path=str(protected_path),
        manifest_path=str(manifest_path),
        source_zip_path=str(source_zip),
        encryption_method="7z AES-256",
        access_code_hint=f"访问码末尾：{code[-4:]}",
        access_code_hash=access_code_hash,
        size_bytes=protected_path.stat().st_size if protected_path.is_file() else 0,
        redaction_enabled=source_package.redaction_enabled,
        access_code=code,
        packaging_format="7z AES-256",
        checksum_sha256=checksum_sha256,
        share_audit_id=audit_record.audit_id,
        share_audit_path=str(_diagnostic_share_audit_path(root)),
    )
    return _append_protected_diagnostic_record(root, record)

def _read_protected_diagnostic_payload(protected_path: str | Path) -> dict[str, Any]:
    payload = _read_json(Path(protected_path), {})
    if not isinstance(payload, dict) or payload.get("format") != "yolo-diagnostic-protected-v1":
        raise ValueError("访问码保护诊断包格式不正确。")
    return payload

def verify_encrypted_diagnostic_access(protected_path: str | Path, access_code: str) -> bool:
    """校验访问码是否能打开受保护诊断包。"""

    try:
        path = Path(protected_path)
        if path.suffix.lower() == ".7z":
            py7zr = _require_py7zr()
            with py7zr.SevenZipFile(path, mode="r", password=access_code) as archive:
                archive.getnames()
                archive.test()
                archive.testzip()
            return True
        payload = _read_protected_diagnostic_payload(protected_path)
        salt = _b64decode(str(payload.get("salt", "")))
        nonce = _b64decode(str(payload.get("nonce", "")))
        cipher = _b64decode(str(payload.get("ciphertext", "")))
        expected = _b64decode(str(payload.get("hmac", "")))
        key = _derive_diagnostic_key(access_code, salt, int(payload.get("iterations", 200_000) or 200_000))
        aad = f"{payload.get('package_id', '')}|{payload.get('source_name', '')}|{payload.get('created_at', '')}".encode("utf-8")
        actual = hmac.new(key, aad + nonce + cipher, hashlib.sha256).digest()
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False

def extract_encrypted_diagnostic_package(
    protected_path: str | Path,
    access_code: str,
    *,
    output_dir: str | Path | None = None,
) -> dict[str, str]:
    """使用访问码解出原始脱敏诊断 ZIP。"""

    source_path = Path(protected_path)
    if source_path.suffix.lower() == ".7z":
        if not verify_encrypted_diagnostic_access(source_path, access_code):
            raise ValueError("访问码不正确，无法解开诊断包。")
        py7zr = _require_py7zr()
        target_dir = Path(output_dir) if output_dir else source_path.with_suffix("").parent / "decrypted"
        target_dir.mkdir(parents=True, exist_ok=True)
        with py7zr.SevenZipFile(source_path, mode="r", password=access_code) as archive:
            names = archive.getnames()
            archive.extractall(path=target_dir)
        output_path = target_dir / names[0] if names else target_dir
        return {
            "package_id": source_path.stem,
            "output_path": str(output_path),
            "source_package_id": source_path.stem,
        }

    payload = _read_protected_diagnostic_payload(protected_path)
    if not verify_encrypted_diagnostic_access(protected_path, access_code):
        raise ValueError("访问码不正确，无法解开诊断包。")
    salt = _b64decode(str(payload.get("salt", "")))
    nonce = _b64decode(str(payload.get("nonce", "")))
    cipher = _b64decode(str(payload.get("ciphertext", "")))
    key = _derive_diagnostic_key(access_code, salt, int(payload.get("iterations", 200_000) or 200_000))
    plain = _xor_with_keystream(cipher, key, nonce)
    target_dir = Path(output_dir) if output_dir else Path(protected_path).with_suffix("").parent / "decrypted"
    target_dir.mkdir(parents=True, exist_ok=True)
    output_path = target_dir / str(payload.get("source_name") or f"{payload.get('source_package_id', 'diagnostic')}.zip")
    output_path.write_bytes(plain)
    return {
        "package_id": str(payload.get("package_id", "")),
        "output_path": str(output_path),
        "source_package_id": str(payload.get("source_package_id", "")),
    }
