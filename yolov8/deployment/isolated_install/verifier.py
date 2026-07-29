"""Install a wheel into an empty target and execute its packaged GUI probe."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import locale
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory, TemporaryFile

from yolov8.deployment.isolated_install.models import (
    IsolatedInstallReport,
    IsolatedInstallSettings,
)
from yolov8.simulation.executor import terminate_process_tree
from yolov8.utils.common.process_utils import prepare_subprocess_command


class IsolatedInstallVerificationError(RuntimeError):
    """Raised when installation or the installed GUI probe fails."""


@dataclass(frozen=True)
class IsolatedInstallVerificationResult:
    report: IsolatedInstallReport
    target_root: Path | None
    launcher_path: Path | None
    install_output: str
    probe_output: str
    artifacts_preserved: bool = True


@dataclass(frozen=True)
class _ProcessResult:
    returncode: int
    output: str


def _trim_output(output: str, settings: IsolatedInstallSettings) -> str:
    return output.strip()[-settings.output_max_chars :]


def _read_output_tail(
    output_file,
    settings: IsolatedInstallSettings,
) -> str:
    output_file.flush()
    output_file.seek(0, os.SEEK_END)
    size = output_file.tell()
    maximum_bytes = settings.output_max_chars * 4
    output_file.seek(max(0, size - maximum_bytes))
    payload = output_file.read()
    encoding = locale.getpreferredencoding(False) or "utf-8"
    return _trim_output(
        payload.decode(encoding, errors="replace"),
        settings,
    )


def _run_process(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str] | None,
    timeout_seconds: float,
    settings: IsolatedInstallSettings,
) -> _ProcessResult:
    creation_flags = (
        getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0
    )
    arguments = prepare_subprocess_command(command)
    with TemporaryFile(mode="w+b") as output_file:
        process = subprocess.Popen(  # noqa: S603 - executable resolved above
            arguments,
            cwd=cwd,
            env=env,
            stdout=output_file,
            stderr=subprocess.STDOUT,
            creationflags=creation_flags,
        )
        try:
            returncode = process.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired as exc:
            terminate_process_tree(
                process,
                settings.terminate_timeout_seconds,
            )
            try:
                process.wait(
                    timeout=max(
                        settings.terminate_timeout_seconds,
                        0.1,
                    )
                )
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            output = _read_output_tail(output_file, settings)
            raise IsolatedInstallVerificationError(
                f"Process timed out: {subprocess.list2cmdline(command)}\n{output}"
            ) from exc
        return _ProcessResult(
            returncode,
            _read_output_tail(output_file, settings),
        )


def _prepare_target_root(
    target_root: Path, settings: IsolatedInstallSettings
) -> tuple[Path, Path]:
    settings.validate()
    candidate = target_root.expanduser()
    if candidate.is_symlink():
        raise IsolatedInstallVerificationError(
            f"Isolated target must not be a symlink: {candidate}"
        )
    try:
        if candidate.exists():
            if not candidate.is_dir():
                raise IsolatedInstallVerificationError(
                    f"Isolated target is not a directory: {candidate}"
                )
            if any(candidate.iterdir()):
                raise IsolatedInstallVerificationError(
                    f"Isolated target must be empty: {candidate}"
                )
        candidate.mkdir(parents=True, exist_ok=True)
        root = candidate.resolve(strict=True)
        site_packages = root / settings.site_packages_directory
        runtime = root / settings.runtime_directory
        site_packages.mkdir()
        runtime.mkdir()
        return site_packages, runtime
    except IsolatedInstallVerificationError:
        raise
    except OSError as exc:
        raise IsolatedInstallVerificationError(
            f"Failed to prepare isolated target {candidate}: {exc}"
        ) from exc


def _probe_environment(
    site_packages: Path, settings: IsolatedInstallSettings
) -> dict[str, str]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(site_packages)
    environment["PYTHONNOUSERSITE"] = "1"
    environment["QT_QPA_PLATFORM"] = settings.qt_platform
    environment["YOLOV8_DISABLE_AUTO_INSTALL"] = (
        "1" if settings.disable_auto_install else "0"
    )
    environment["YOLOV8_ENABLE_SYSTEM_TRAY"] = (
        "1" if settings.enable_system_tray else "0"
    )
    return environment


def _find_gui_launcher(site_packages: Path, settings: IsolatedInstallSettings) -> Path:
    launcher_name = settings.required_gui_entrypoint
    candidates = []
    for directory_name in ("bin", "Scripts"):
        directory = site_packages / directory_name
        if directory.is_dir():
            candidates.extend(
                path
                for path in directory.glob(f"{launcher_name}*")
                if (
                    not path.is_symlink()
                    and path.is_file()
                    and path.stat().st_size > 0
                    and path.resolve().is_relative_to(site_packages.resolve())
                )
            )
    if not candidates:
        raise IsolatedInstallVerificationError(
            f"pip did not install GUI launcher: {launcher_name}"
        )
    return sorted(candidates, key=lambda path: (len(path.name), path.name.casefold()))[
        0
    ]


def _verify_in_target(
    wheel_path: Path,
    python_executable: Path,
    target_root: Path,
    settings: IsolatedInstallSettings,
) -> IsolatedInstallVerificationResult:
    settings.validate()
    raw_wheel = wheel_path.expanduser()
    if raw_wheel.is_symlink():
        raise IsolatedInstallVerificationError(
            f"Wheel must not be a symlink: {raw_wheel}"
        )
    try:
        wheel = raw_wheel.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise IsolatedInstallVerificationError(
            f"Wheel does not exist: {raw_wheel}"
        ) from exc
    try:
        python = python_executable.expanduser().resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise IsolatedInstallVerificationError(
            f"Python executable does not exist: {python_executable}"
        ) from exc
    if not wheel.is_file() or wheel.suffix.casefold() != ".whl":
        raise IsolatedInstallVerificationError(f"Wheel does not exist: {wheel}")
    if wheel.stat().st_size <= 0:
        raise IsolatedInstallVerificationError(f"Wheel is empty: {wheel}")
    if wheel.stat().st_size > settings.max_wheel_bytes:
        raise IsolatedInstallVerificationError(
            f"Wheel exceeds configured size limit: {wheel}"
        )
    if not python.is_file():
        raise IsolatedInstallVerificationError(
            f"Python executable does not exist: {python}"
        )

    site_packages, runtime = _prepare_target_root(target_root, settings)
    install = _run_process(
        [
            str(python),
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--no-deps",
            "--target",
            str(site_packages),
            str(wheel),
        ],
        cwd=runtime,
        env=None,
        timeout_seconds=settings.pip_timeout_seconds,
        settings=settings,
    )
    if install.returncode != 0:
        raise IsolatedInstallVerificationError(
            f"Wheel installation failed:\n{install.output}"
        )
    launcher_path = _find_gui_launcher(site_packages, settings)

    report_path = runtime / settings.report_filename
    probe = _run_process(
        [
            str(python),
            "-m",
            "yolov8.deployment.isolated_install.probe",
            "--report",
            str(report_path),
        ],
        cwd=runtime,
        env=_probe_environment(site_packages, settings),
        timeout_seconds=settings.probe_timeout_seconds,
        settings=settings,
    )
    if report_path.is_symlink() or not report_path.is_file():
        raise IsolatedInstallVerificationError(
            f"Installed probe did not create a report:\n{probe.output}"
        )
    if report_path.stat().st_size > settings.max_report_bytes:
        raise IsolatedInstallVerificationError(
            "Installed probe report exceeds configured size limit"
        )
    try:
        report = IsolatedInstallReport.from_dict(
            json.loads(report_path.read_text(encoding="utf-8"))
        )
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        raise IsolatedInstallVerificationError(
            f"Installed probe report is invalid: {exc}\n{probe.output}"
        ) from exc
    if probe.returncode != 0:
        details = "; ".join(report.errors)
        raise IsolatedInstallVerificationError(
            f"Installed probe exited with {probe.returncode}: "
            f"{details or 'no structured error'}\n{probe.output}"
        )
    try:
        report.validate(site_packages, settings)
    except ValueError as exc:
        raise IsolatedInstallVerificationError(
            f"Installed probe failed: {exc}\n{probe.output}"
        ) from exc
    return IsolatedInstallVerificationResult(
        report,
        target_root.resolve(),
        launcher_path,
        install.output,
        probe.output,
        True,
    )


def verify_isolated_install(
    wheel_path: str | Path,
    *,
    python_executable: str | Path = sys.executable,
    target_root: str | Path | None = None,
    settings: IsolatedInstallSettings | None = None,
) -> IsolatedInstallVerificationResult:
    """Verify a wheel in a caller-owned empty directory or a temporary directory."""
    resolved_settings = settings or IsolatedInstallSettings.from_config()
    resolved_settings.validate()
    try:
        wheel = Path(wheel_path)
        python = Path(python_executable)
    except TypeError as exc:
        raise IsolatedInstallVerificationError(
            "wheel_path and python_executable must be filesystem paths"
        ) from exc
    if target_root is not None:
        try:
            target = Path(target_root)
        except TypeError as exc:
            raise IsolatedInstallVerificationError(
                "target_root must be a filesystem path"
            ) from exc
        return _verify_in_target(
            wheel,
            python,
            target,
            resolved_settings,
        )
    with TemporaryDirectory(
        prefix=resolved_settings.temporary_prefix
    ) as temporary_root:
        result = _verify_in_target(
            wheel,
            python,
            Path(temporary_root),
            resolved_settings,
        )
    return replace(
        result,
        target_root=None,
        launcher_path=None,
        artifacts_preserved=False,
    )


__all__ = [
    "IsolatedInstallVerificationError",
    "IsolatedInstallVerificationResult",
    "verify_isolated_install",
]
