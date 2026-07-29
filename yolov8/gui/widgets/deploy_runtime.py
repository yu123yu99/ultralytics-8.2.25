"""Isolated deployment execution and transactional package publication."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
from typing import Any, Callable, Mapping
from uuid import uuid4
import zipfile

from yolov8.deployment.package_verification import run_package_verification
from yolov8.utils.common.filesystem_retry import (
    FilesystemRetrySettings,
    retry_filesystem_access_error,
)
from yolov8.utils.common.interprocess_file_lock import interprocess_file_lock

from .deploy_subprocess_protocol import DEPLOY_PROTOCOL_SCHEMA_VERSION


_SIDECAR_SUFFIXES = (".cfg", ".names", ".yaml", ".yml")


def _config_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return bool(value)
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return default


def _simple_name(value: Any, field_name: str) -> str:
    name = str(value or "").strip()
    if (
        not name
        or name in {".", ".."}
        or Path(name).name != name
        or "/" in name
        or "\\" in name
    ):
        raise ValueError(f"{field_name} must be one simple name")
    return name


@dataclass(frozen=True, slots=True)
class DeploymentPublicationSettings:
    destination_root: Path
    package_name: str
    compress: bool
    lock_filename: str
    lock_timeout_ms: int
    lock_poll_ms: int
    filesystem_retry_attempts: int
    filesystem_retry_delay_seconds: float

    @classmethod
    def from_config(cls, config: Any) -> "DeploymentPublicationSettings":
        destination_root = Path(
            str(config.get("deployment.package_dir", "deploy_package") or "deploy_package")
        ).expanduser().resolve()
        package_name = _simple_name(
            config.get("deployment.package_name", "yolov8_deploy_package"),
            "deployment.package_name",
        )
        lock_filename = _simple_name(
            config.get(
                "deployment.package_build.lock_filename",
                ".deployment-package.lock",
            ),
            "deployment.package_build.lock_filename",
        )
        lock_timeout_ms = int(
            config.get("deployment.package_build.lock_timeout_ms", 30000)
        )
        lock_poll_ms = int(
            config.get("deployment.package_build.lock_poll_ms", 50)
        )
        attempts = int(
            config.get("deployment.package_build.filesystem_retry_attempts", 5)
        )
        delay = float(
            config.get(
                "deployment.package_build.filesystem_retry_delay_seconds",
                0.1,
            )
        )
        if lock_timeout_ms <= 0 or lock_poll_ms <= 0:
            raise ValueError("deployment package lock timings must be positive")
        if attempts <= 0 or delay < 0:
            raise ValueError("deployment package filesystem retry settings are invalid")
        return cls(
            destination_root=destination_root,
            package_name=package_name,
            compress=_config_bool(config.get("deployment.compress", False)),
            lock_filename=lock_filename,
            lock_timeout_ms=lock_timeout_ms,
            lock_poll_ms=lock_poll_ms,
            filesystem_retry_attempts=attempts,
            filesystem_retry_delay_seconds=delay,
        )


@dataclass(frozen=True, slots=True)
class DeploymentJobRequest:
    model_path: Path
    request_dir: Path
    config_path: Path
    run_benchmark: bool
    validate_after_deploy: bool
    package_name: str
    compress: bool

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "DeploymentJobRequest":
        if payload.get("schema_version") != DEPLOY_PROTOCOL_SCHEMA_VERSION:
            raise ValueError("unsupported deploy request schema version")
        model_path = Path(str(payload.get("model_path") or "")).expanduser().resolve()
        request_dir = Path(str(payload.get("request_dir") or "")).expanduser().resolve()
        config_path = Path(str(payload.get("config_path") or "")).expanduser().resolve()
        run_benchmark = payload.get("run_benchmark")
        validate_after_deploy = payload.get("validate_after_deploy")
        compress = payload.get("compress")
        package_name = _simple_name(payload.get("package_name"), "package_name")

        if not model_path.is_file():
            raise FileNotFoundError(f"deployment model does not exist: {model_path}")
        if not request_dir.is_dir():
            raise FileNotFoundError(f"deployment request directory does not exist: {request_dir}")
        if not config_path.is_file() or not config_path.is_relative_to(request_dir):
            raise FileNotFoundError("deployment config must be inside the request directory")
        if not isinstance(run_benchmark, bool):
            raise ValueError("run_benchmark must be a boolean")
        if not isinstance(validate_after_deploy, bool):
            raise ValueError("validate_after_deploy must be a boolean")
        if not isinstance(compress, bool):
            raise ValueError("compress must be a boolean")
        return cls(
            model_path=model_path,
            request_dir=request_dir,
            config_path=config_path,
            run_benchmark=run_benchmark,
            validate_after_deploy=validate_after_deploy,
            package_name=package_name,
            compress=compress,
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": DEPLOY_PROTOCOL_SCHEMA_VERSION,
            "model_path": str(self.model_path),
            "request_dir": str(self.request_dir),
            "config_path": str(self.config_path),
            "run_benchmark": self.run_benchmark,
            "validate_after_deploy": self.validate_after_deploy,
            "package_name": self.package_name,
            "compress": self.compress,
        }


@dataclass(frozen=True, slots=True)
class StagedDeploymentArtifacts:
    package_dir: Path
    archive_path: Path | None
    size_bytes: int
    verification: dict[str, Any] | None


def build_deployment_config_snapshot(
    config_data: Mapping[str, Any],
    request_dir: Path,
    publication: DeploymentPublicationSettings,
    *,
    platform: str,
    use_onnx: bool,
    use_trt: bool,
    use_fp16: bool,
) -> dict[str, Any]:
    """Create a private per-job config without mutating the live manager."""

    payload = deepcopy(dict(config_data))
    deployment = payload.setdefault("deployment", {})
    paths = payload.setdefault("paths", {})
    optimization = payload.setdefault("optimization", {})
    if not isinstance(deployment, dict) or not isinstance(paths, dict):
        raise ValueError("deployment and paths configuration must be mappings")
    if not isinstance(optimization, dict):
        raise ValueError("optimization configuration must be a mapping")
    deploy_optimization = deployment.setdefault("optimization", {})
    if not isinstance(deploy_optimization, dict):
        raise ValueError("deployment.optimization configuration must be a mapping")

    deployment["target_platform"] = str(platform or "").strip() or "edge"
    deployment["package_dir"] = str((request_dir / "packages").resolve())
    deployment["package_name"] = publication.package_name
    deployment["compress"] = publication.compress
    deploy_optimization["onnx"] = bool(use_onnx)
    deploy_optimization["tensorrt"] = bool(use_trt)
    deploy_optimization["fp16"] = bool(use_fp16)
    optimization["fp16"] = bool(use_fp16)
    paths["output"] = str((request_dir / "runs").resolve())
    return payload


def _copy_model_inputs(model_path: Path, request_dir: Path) -> Path:
    source_dir = request_dir / "source"
    source_dir.mkdir(parents=True, exist_ok=False)
    staged_model = source_dir / model_path.name
    shutil.copy2(model_path, staged_model)
    for suffix in _SIDECAR_SUFFIXES:
        sidecar = model_path.with_suffix(suffix)
        if sidecar.is_file():
            shutil.copy2(sidecar, source_dir / sidecar.name)
    return staged_model


def _assert_inside_request(path: Path, request_dir: Path) -> Path:
    resolved = path.expanduser().resolve(strict=True)
    if not resolved.is_relative_to(request_dir.resolve()):
        raise RuntimeError(f"deployment artifact escaped its staging directory: {resolved}")
    return resolved


def deployment_artifact_size_bytes(path: str | Path) -> int:
    artifact = Path(path).expanduser().resolve(strict=True)
    if artifact.is_file():
        return artifact.stat().st_size
    if not artifact.is_dir():
        raise OSError(f"deployment artifact is neither a file nor a directory: {artifact}")
    return sum(child.stat().st_size for child in artifact.rglob("*") if child.is_file())


def validate_staged_package(package_dir: str | Path) -> Path:
    package = Path(package_dir).expanduser().resolve(strict=True)
    if not package.is_dir():
        raise RuntimeError(f"deployment package is not a directory: {package}")
    for child_name in ("models", "scripts", "configs"):
        child = package / child_name
        if not child.is_dir():
            raise RuntimeError(f"deployment package is missing directory: {child_name}")
    if not any((package / "models").iterdir()):
        raise RuntimeError("deployment package contains no model artifact")
    return package


def validate_staged_archive(archive_path: str | Path) -> Path:
    archive = Path(archive_path).expanduser().resolve(strict=True)
    if not archive.is_file() or archive.stat().st_size <= 0:
        raise RuntimeError(f"deployment archive is invalid: {archive}")
    with zipfile.ZipFile(archive) as stream:
        if not stream.namelist():
            raise RuntimeError(f"deployment archive is empty: {archive}")
        corrupt_member = stream.testzip()
        if corrupt_member is not None:
            raise RuntimeError(f"deployment archive contains a corrupt member: {corrupt_member}")
    return archive


def execute_staged_deployment(
    request: DeploymentJobRequest,
    *,
    progress: Callable[[int, str], None] | None = None,
) -> StagedDeploymentArtifacts:
    notify = progress or (lambda _value, _message: None)
    notify(5, "正在准备隔离部署环境...")
    staged_model = _copy_model_inputs(request.model_path, request.request_dir)

    from yolov8.deployment.deployer import UnifiedEdgeDeployer

    notify(15, "正在导出模型并创建部署包...")
    deployer = UnifiedEdgeDeployer(
        str(request.config_path),
        auto_detect=False,
        validate_config=False,
    )
    result = deployer.deploy(
        model_path=str(staged_model),
        run_benchmark=request.run_benchmark,
    )
    if result.get("status") != "success":
        raise RuntimeError(str(result.get("error") or "deployment package creation failed"))

    raw_artifact = Path(str(result.get("artifact_path") or ""))
    if request.compress:
        archive_path = _assert_inside_request(raw_artifact, request.request_dir)
        package_dir = _assert_inside_request(archive_path.with_suffix(""), request.request_dir)
        validate_staged_archive(archive_path)
    else:
        package_dir = _assert_inside_request(raw_artifact, request.request_dir)
        archive_path = None
    validate_staged_package(package_dir)
    if package_dir.name != request.package_name:
        raise RuntimeError("deployment subprocess produced an unexpected package name")

    verification = None
    if request.validate_after_deploy:
        notify(85, "正在验证部署包...")
        verification = run_package_verification(
            str(archive_path or package_dir),
            deployer.config_manager,
        )
    notify(95, "部署包已完成，等待发布...")
    artifact = archive_path or package_dir
    return StagedDeploymentArtifacts(
        package_dir=package_dir,
        archive_path=archive_path,
        size_bytes=deployment_artifact_size_bytes(artifact),
        verification=verification,
    )


def _remove_path(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def publish_deployment_artifacts(
    staged_package_dir: str | Path,
    staged_archive_path: str | Path | None,
    settings: DeploymentPublicationSettings,
) -> Path:
    """Publish the package directory and optional ZIP as one rollback unit."""

    staged_dir = validate_staged_package(staged_package_dir)
    if staged_dir.name != settings.package_name:
        raise RuntimeError("staged deployment package name does not match publication settings")
    staged_archive = (
        validate_staged_archive(staged_archive_path)
        if staged_archive_path is not None
        else None
    )
    if settings.compress != (staged_archive is not None):
        raise RuntimeError("staged deployment archive does not match compression settings")

    root = settings.destination_root
    root.mkdir(parents=True, exist_ok=True)
    target_dir = (root / settings.package_name).resolve()
    target_archive = (root / f"{settings.package_name}.zip").resolve()
    retry_settings = FilesystemRetrySettings(
        attempts=settings.filesystem_retry_attempts,
        delay_seconds=settings.filesystem_retry_delay_seconds,
    )

    def retry(operation):
        return retry_filesystem_access_error(operation, retry_settings)

    stage_by_target = {target_dir: staged_dir}
    if staged_archive is not None:
        stage_by_target[target_archive] = staged_archive
    managed_targets = (target_dir, target_archive)
    backups: dict[Path, Path] = {}
    moved_targets: list[Path] = []

    with interprocess_file_lock(
        root / settings.lock_filename,
        timeout_ms=settings.lock_timeout_ms,
        poll_ms=settings.lock_poll_ms,
    ):
        try:
            for target in managed_targets:
                if retry(lambda target=target: target.exists() or target.is_symlink()):
                    backup = target.with_name(
                        f".{target.name}.deploy-backup-{uuid4().hex}"
                    )
                    retry(lambda target=target, backup=backup: os.replace(target, backup))
                    backups[target] = backup

            for target, staged in stage_by_target.items():
                retry(lambda target=target, staged=staged: os.replace(staged, target))
                moved_targets.append(target)

            validate_staged_package(target_dir)
            if staged_archive is not None:
                validate_staged_archive(target_archive)
        except Exception:
            for target in reversed(moved_targets):
                if target.exists() or target.is_symlink():
                    _remove_path(target)
            for target, backup in backups.items():
                if backup.exists() or backup.is_symlink():
                    retry(lambda target=target, backup=backup: os.replace(backup, target))
            raise

        for backup in backups.values():
            if backup.exists() or backup.is_symlink():
                _remove_path(backup)

    return target_archive if staged_archive is not None else target_dir


__all__ = [
    "DeploymentJobRequest",
    "DeploymentPublicationSettings",
    "StagedDeploymentArtifacts",
    "build_deployment_config_snapshot",
    "deployment_artifact_size_bytes",
    "execute_staged_deployment",
    "publish_deployment_artifacts",
    "validate_staged_archive",
    "validate_staged_package",
]
