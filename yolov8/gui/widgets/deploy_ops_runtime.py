"""Execution and publication for deploy-page site operations."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Mapping

from yolov8.utils.common.artifact_bundle_transaction import (
    ArtifactBundleItem,
    ArtifactBundleTransaction,
)
from yolov8.utils.common.filesystem_retry import FilesystemRetrySettings
from yolov8.utils.ops_acceptance_gate_field import run_operation_gate_check
from yolov8.utils.ops_feature_hub_records_core import (
    DeploymentUpgradeCheck,
    SiteBackupPreview,
    SiteBackupRecord,
)
from yolov8.utils.ops_field_upgrade_assistant import run_field_upgrade_assistant
from yolov8.utils.ops_field_upgrade_config import FieldUpgradeSettings
from yolov8.utils.ops_site_backup import (
    create_site_backup_package,
    preview_site_backup_restore,
    publish_staged_site_backup_package,
    restore_site_backup_package,
    verify_site_backup_package,
)

from .deploy_aux_runtime import DeployAuxJobRequest


OPS_JOB_KINDS = frozenset(
    {
        "site_backup",
        "site_verify",
        "site_preview",
        "site_restore",
        "upgrade_assistant",
    }
)
_RESTORE_MODULES = frozenset({"config", "ops", "weights"})


def _inside_request(value: Any, request: DeployAuxJobRequest, field_name: str) -> Path:
    path = Path(str(value or "")).expanduser().resolve(strict=True)
    if not path.is_relative_to(request.request_dir.resolve()):
        raise RuntimeError(f"{field_name} escaped operation staging: {path}")
    return path


def _backup_directory(
    value: Any,
    field_name: str,
    project_root: Path,
) -> Path:
    path = Path(str(value or "")).expanduser()
    if not path.is_absolute():
        path = project_root / path
    path = path.resolve(strict=True)
    if not path.is_dir():
        raise NotADirectoryError(f"{field_name} is not a directory: {path}")
    return path


def _restore_modules(value: Any) -> list[str]:
    if not isinstance(value, list):
        raise ValueError("site restore modules must be a list")
    modules = [str(item).strip().lower() for item in value]
    if not modules:
        raise ValueError("at least one site restore module must be selected")
    if len(modules) != len(set(modules)):
        raise ValueError("site restore modules must be unique")
    unknown = set(modules) - _RESTORE_MODULES
    if unknown:
        raise ValueError(
            "unsupported site restore modules: " + ", ".join(sorted(unknown))
        )
    return modules


def _execute_site_backup(
    request: DeployAuxJobRequest,
    progress: Callable[[int, str], None],
) -> dict[str, Any]:
    include_weights = request.parameters.get("include_weights")
    if not isinstance(include_weights, bool):
        raise ValueError("site backup include_weights must be a boolean")
    note = str(request.parameters.get("note") or "")
    progress(5, "正在收集站点配置、运维记录和模型权重...")
    record = create_site_backup_package(
        project_root=request.project_root,
        include_weights=include_weights,
        note=note,
        output_root=request.request_dir / "artifacts",
        record_index=False,
    )
    _inside_request(record.backup_dir, request, "site backup directory")
    _inside_request(record.zip_path, request, "site backup ZIP")
    progress(95, "站点备份已完成校验，等待发布...")
    return {"record": asdict(record)}


def _execute_site_verify(
    request: DeployAuxJobRequest,
    progress: Callable[[int, str], None],
) -> dict[str, Any]:
    backup_dir = _backup_directory(
        request.parameters.get("backup_dir"),
        "site backup",
        request.project_root,
    )
    progress(10, "正在计算站点备份文件哈希...")
    result = verify_site_backup_package(
        backup_dir,
        project_root=request.project_root,
    )
    progress(100, "站点备份完整性校验完成")
    return result


def _execute_site_preview(
    request: DeployAuxJobRequest,
    progress: Callable[[int, str], None],
) -> dict[str, Any]:
    backup_dir = _backup_directory(
        request.parameters.get("backup_dir"),
        "site backup",
        request.project_root,
    )
    progress(10, "正在核对可恢复模块和文件签名...")
    preview = preview_site_backup_restore(
        backup_dir,
        project_root=request.project_root,
    )
    progress(100, "站点恢复预览已生成")
    return asdict(preview)


def _execute_site_restore_preflight(
    request: DeployAuxJobRequest,
    progress: Callable[[int, str], None],
) -> dict[str, Any]:
    backup_dir = _backup_directory(
        request.parameters.get("backup_dir"),
        "site backup",
        request.project_root,
    )
    modules = _restore_modules(request.parameters.get("restore_modules"))
    progress(5, "正在执行站点恢复完整性预检...")
    verification = verify_site_backup_package(
        backup_dir,
        project_root=request.project_root,
    )
    preview = preview_site_backup_restore(
        backup_dir,
        project_root=request.project_root,
    )
    progress(95, "站点恢复预检完成，等待门禁与事务提交...")
    return {
        "verification": verification,
        "preview": asdict(preview),
        "restore_modules": modules,
    }


def _execute_upgrade_assistant(
    request: DeployAuxJobRequest,
    progress: Callable[[int, str], None],
) -> dict[str, Any]:
    package_dir = str(request.parameters.get("package_dir") or "").strip()
    current_model_path = str(
        request.parameters.get("current_model_path") or ""
    ).strip()
    report_dir = request.request_dir / "artifacts" / "upgrade_reports"
    progress(5, "正在核对交付包、配置和运行环境...")
    result = run_field_upgrade_assistant(
        package_dir=package_dir or None,
        project_root=request.project_root,
        current_model_path=current_model_path or None,
        report_dir=report_dir,
    )
    _inside_request(result.report_path, request, "upgrade assistant report")
    progress(95, "升级助手检查完成，等待发布报告...")
    return asdict(result)


def execute_deploy_ops_job(
    request: DeployAuxJobRequest,
    *,
    progress: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    notify = progress or (lambda _value, _message: None)
    if request.kind == "site_backup":
        return _execute_site_backup(request, notify)
    if request.kind == "site_verify":
        return _execute_site_verify(request, notify)
    if request.kind == "site_preview":
        return _execute_site_preview(request, notify)
    if request.kind == "site_restore":
        return _execute_site_restore_preflight(request, notify)
    if request.kind == "upgrade_assistant":
        return _execute_upgrade_assistant(request, notify)
    raise ValueError(f"unsupported deploy operation job: {request.kind}")


def _publish_site_backup(
    request: DeployAuxJobRequest,
    result: Mapping[str, Any],
) -> SiteBackupRecord:
    payload = result.get("record")
    if not isinstance(payload, dict):
        raise RuntimeError("site backup subprocess returned an invalid record")
    record = SiteBackupRecord(**payload)
    _inside_request(record.backup_dir, request, "site backup directory")
    _inside_request(record.zip_path, request, "site backup ZIP")
    return publish_staged_site_backup_package(
        record,
        project_root=request.project_root,
    )


def _publish_site_verify(result: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(result.get("ok"), bool):
        raise RuntimeError("site verification result is missing its status")
    issues = result.get("issues")
    if not isinstance(issues, list) or not all(
        isinstance(item, str) for item in issues
    ):
        raise RuntimeError("site verification issues must be a list of strings")
    return dict(result)


def _publish_site_preview(result: Mapping[str, Any]) -> SiteBackupPreview:
    return SiteBackupPreview(**dict(result))


def _publish_site_restore(
    request: DeployAuxJobRequest,
    result: Mapping[str, Any],
) -> dict[str, Any]:
    requested_modules = _restore_modules(
        request.parameters.get("restore_modules")
    )
    returned_modules = _restore_modules(result.get("restore_modules"))
    if requested_modules != returned_modules:
        raise RuntimeError("site restore subprocess changed the selected modules")
    verification = _publish_site_verify(
        result.get("verification")
        if isinstance(result.get("verification"), dict)
        else {}
    )
    _publish_site_preview(
        result.get("preview") if isinstance(result.get("preview"), dict) else {}
    )
    backup_dir = _backup_directory(
        request.parameters.get("backup_dir"),
        "site backup",
        request.project_root,
    )
    gate = run_operation_gate_check(
        "site_restore",
        project_root=request.project_root,
        backup_dir=backup_dir,
        restore_modules=requested_modules,
    )
    if not gate.allowed:
        return {
            "status": "blocked",
            "gate": asdict(gate),
            "verification": verification,
        }
    restored = restore_site_backup_package(
        backup_dir,
        project_root=request.project_root,
        restore_weights="weights" in requested_modules,
        restore_modules=requested_modules,
    )
    return {
        "status": "restored",
        "gate": asdict(gate),
        "result": restored,
    }


def _publish_upgrade_assistant(
    request: DeployAuxJobRequest,
    result: Mapping[str, Any],
    retry_settings: FilesystemRetrySettings,
) -> DeploymentUpgradeCheck:
    check = DeploymentUpgradeCheck(**dict(result))
    staged_report = _inside_request(
        check.report_path,
        request,
        "upgrade assistant report",
    )
    if not staged_report.is_file() or staged_report.stat().st_size <= 0:
        raise RuntimeError("upgrade assistant report is empty")
    settings = FieldUpgradeSettings.from_config(request.project_root)
    destination = settings.report_dir / staged_report.name
    if destination.exists():
        raise FileExistsError(f"upgrade assistant report already exists: {destination}")
    ArtifactBundleTransaction(retry_settings).commit(
        [ArtifactBundleItem(staged_report, destination)]
    )
    payload = asdict(check)
    payload["report_path"] = str(destination.resolve())
    return DeploymentUpgradeCheck(**payload)


def publish_deploy_ops_result(
    request: DeployAuxJobRequest,
    result: Mapping[str, Any],
    retry_settings: FilesystemRetrySettings,
) -> Any:
    if request.kind == "site_backup":
        return _publish_site_backup(request, result)
    if request.kind == "site_verify":
        return _publish_site_verify(result)
    if request.kind == "site_preview":
        return _publish_site_preview(result)
    if request.kind == "site_restore":
        return _publish_site_restore(request, result)
    if request.kind == "upgrade_assistant":
        return _publish_upgrade_assistant(request, result, retry_settings)
    raise ValueError(f"unsupported deploy operation job: {request.kind}")


__all__ = [
    "OPS_JOB_KINDS",
    "execute_deploy_ops_job",
    "publish_deploy_ops_result",
]
