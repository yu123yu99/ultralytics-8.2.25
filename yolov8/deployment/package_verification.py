"""Deployment package verification outside of the GUI layer."""

from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import tempfile
from typing import Any, Iterator
import zipfile

from yolov8.deployment.package_verification_config import (
    PackageVerificationConfig,
    resolve_package_verification_config,
)
from yolov8.utils.common.process_utils import (
    prepare_subprocess_command,
    terminate_process_tree,
)


def _verification_timeout_sec(config: Any) -> float:
    return resolve_package_verification_config(config).process_timeout_sec


def _verification_terminate_timeout_sec(config: Any) -> float:
    return resolve_package_verification_config(config).terminate_timeout_sec


def _verification_package_root(package_path: str | os.PathLike[str]) -> Path:
    package = Path(package_path).expanduser()
    if package.is_dir():
        return package
    if package.is_file() and package.suffix.lower() == ".zip":
        expanded_dir = package.with_suffix("")
        if expanded_dir.is_dir():
            return expanded_dir
    return package


def _validated_archive_members(
    archive: zipfile.ZipFile,
    settings: PackageVerificationConfig,
) -> list[tuple[zipfile.ZipInfo, PurePosixPath]]:
    members = archive.infolist()
    if len(members) > settings.max_archive_entries:
        raise ValueError(
            "Deployment archive contains too many entries: "
            f"{len(members)} > {settings.max_archive_entries}"
        )

    total_size = sum(member.file_size for member in members)
    if total_size > settings.max_archive_uncompressed_bytes:
        raise ValueError(
            "Deployment archive is too large after extraction: "
            f"{total_size} > {settings.max_archive_uncompressed_bytes} bytes"
        )

    validated: list[tuple[zipfile.ZipInfo, PurePosixPath]] = []
    seen: set[str] = set()
    for member in members:
        if member.flag_bits & 0x1:
            raise ValueError(f"Encrypted archive entry is not supported: {member.filename}")

        normalized = member.filename.replace("\\", "/")
        relative = PurePosixPath(normalized)
        parts = relative.parts
        if (
            not normalized
            or relative.is_absolute()
            or not parts
            or any(part in {"", ".", ".."} for part in parts)
            or ":" in parts[0]
        ):
            raise ValueError(f"Unsafe archive entry path: {member.filename}")

        collision_key = relative.as_posix().casefold()
        if collision_key in seen:
            raise ValueError(f"Duplicate archive entry path: {member.filename}")
        seen.add(collision_key)

        mode = member.external_attr >> 16
        file_type = stat.S_IFMT(mode)
        if file_type and not stat.S_ISREG(mode) and not stat.S_ISDIR(mode):
            raise ValueError(f"Special archive entry is not supported: {member.filename}")
        validated.append((member, relative))
    return validated


def _extract_archive(
    archive_path: Path,
    destination: Path,
    settings: PackageVerificationConfig,
) -> Path:
    with zipfile.ZipFile(archive_path) as archive:
        members = _validated_archive_members(archive, settings)
        for member, relative in members:
            target = destination.joinpath(*relative.parts)
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)

    direct_script = destination / "scripts" / "verify_deployment.py"
    if direct_script.is_file():
        return destination
    candidates = [
        child
        for child in destination.iterdir()
        if child.is_dir()
        and (child / "scripts" / "verify_deployment.py").is_file()
    ]
    if len(candidates) != 1:
        raise ValueError(
            "Deployment archive must contain exactly one package root with "
            "scripts/verify_deployment.py"
        )
    return candidates[0]


@contextmanager
def _materialized_package_root(
    package_path: str | os.PathLike[str],
    settings: PackageVerificationConfig,
) -> Iterator[Path]:
    package = Path(package_path).expanduser()
    if package.is_dir() or not (
        package.is_file() and package.suffix.lower() == ".zip"
    ):
        yield package
        return

    with tempfile.TemporaryDirectory(prefix="yolov8-package-verification-") as temp:
        yield _extract_archive(package, Path(temp), settings)


def verification_checks(output: str) -> list[dict[str, str]]:
    checks: list[dict[str, str]] = []
    for line in str(output or "").splitlines():
        text = line.strip()
        if not text:
            continue
        level = "info"
        if text.startswith("[OK]"):
            level = "ok"
        elif text.startswith("[ERROR]"):
            level = "error"
        elif text.startswith("[WARN]"):
            level = "warn"
        elif text.lower().startswith("install with:"):
            level = "fix"
        checks.append({"level": level, "message": text})
    return checks


def _verification_summary(
    status: str,
    output: str,
    exit_code: int | None = None,
) -> str:
    checks = verification_checks(output)
    first_error = next(
        (item["message"] for item in checks if item["level"] == "error"),
        "",
    )
    if status == "success":
        return "Deployment package verification passed"
    if status == "timeout":
        return "Deployment package verification timed out"
    if first_error:
        return first_error
    if exit_code is not None:
        return f"Deployment package verification failed with exit code {exit_code}"
    return "Deployment package verification failed"


def _result_payload(
    *,
    status: str,
    package_path: str,
    package_root: str | os.PathLike[str],
    script: str | os.PathLike[str],
    output: str,
    exit_code: int | None,
) -> dict[str, Any]:
    return {
        "status": status,
        "exit_code": exit_code,
        "package_path": package_path,
        "package_root": str(package_root),
        "script": str(script),
        "output": output,
        "checks": verification_checks(output),
        "summary": _verification_summary(status, output, exit_code),
    }


def _coerce_output(output: Any) -> str:
    if isinstance(output, bytes):
        return output.decode("utf-8", errors="replace")
    return str(output or "")


def _run_verifier_process(
    package_path: str,
    package_root: Path,
    settings: PackageVerificationConfig,
) -> dict[str, Any]:
    script = package_root / "scripts" / "verify_deployment.py"
    display_root: str | Path = package_root
    display_script: str | Path = script
    if Path(package_path).suffix.lower() == ".zip":
        display_root = package_path
        display_script = f"{package_path}!/{script.relative_to(package_root).as_posix()}"

    try:
        root_resolved = package_root.resolve(strict=True)
        script_resolved = script.resolve(strict=True)
        script_resolved.relative_to(root_resolved)
    except (FileNotFoundError, OSError, ValueError) as exc:
        output = f"[ERROR] Verification script is unavailable or unsafe: {exc}"
        return _result_payload(
            status="failed",
            package_path=package_path,
            package_root=display_root,
            script=display_script,
            output=output,
            exit_code=None,
        )
    if script.is_symlink() or not script.is_file():
        output = f"[ERROR] Verification script is not a regular file: {script}"
        return _result_payload(
            status="failed",
            package_path=package_path,
            package_root=display_root,
            script=display_script,
            output=output,
            exit_code=None,
        )

    creation_flags = (
        getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        if os.name == "nt"
        else 0
    )
    try:
        process = subprocess.Popen(  # noqa: S603 - active Python and packaged verifier
            prepare_subprocess_command([sys.executable, str(script)]),
            cwd=str(package_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creation_flags,
        )
    except (OSError, ValueError) as exc:
        output = f"[ERROR] Unable to start verification process: {type(exc).__name__}: {exc}"
        return _result_payload(
            status="failed",
            package_path=package_path,
            package_root=display_root,
            script=display_script,
            output=output,
            exit_code=None,
        )

    try:
        output, _ = process.communicate(timeout=settings.process_timeout_sec)
    except subprocess.TimeoutExpired as exc:
        terminate_process_tree(process, settings.terminate_timeout_sec)
        output, _ = process.communicate()
        output = _coerce_output(output) or _coerce_output(exc.output)
        if output:
            output = output.rstrip() + "\n"
        output += (
            "[ERROR] Verification process timed out after "
            f"{settings.process_timeout_sec} seconds"
        )
        return _result_payload(
            status="timeout",
            package_path=package_path,
            package_root=display_root,
            script=display_script,
            output=output,
            exit_code=None,
        )

    output = _coerce_output(output)
    return_code = process.returncode
    exit_code = int(return_code) if isinstance(return_code, int) else None
    contains_error = any(
        check["level"] == "error" for check in verification_checks(output)
    )
    status = (
        "success"
        if exit_code == 0 and not contains_error
        else "failed"
    )
    return _result_payload(
        status=status,
        package_path=package_path,
        package_root=display_root,
        script=display_script,
        output=output,
        exit_code=exit_code,
    )


def run_package_verification(package_path: str, config: Any) -> dict[str, Any]:
    """Run a directory or ZIP package verifier with bounded extraction."""
    package_text = str(package_path)
    display_script = Path(package_text) / "scripts" / "verify_deployment.py"
    try:
        settings = resolve_package_verification_config(config)
        with _materialized_package_root(package_path, settings) as package_root:
            return _run_verifier_process(package_text, package_root, settings)
    except Exception as exc:
        output = f"[ERROR] Deployment package verification could not start: {type(exc).__name__}: {exc}"
        return _result_payload(
            status="failed",
            package_path=package_text,
            package_root=package_text,
            script=display_script,
            output=output,
            exit_code=None,
        )


__all__ = ["run_package_verification", "verification_checks"]
