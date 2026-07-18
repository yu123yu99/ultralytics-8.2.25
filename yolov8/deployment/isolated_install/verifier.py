"""Install a wheel into an empty target and execute its packaged GUI probe."""

from __future__ import annotations

from dataclasses import dataclass
import json
import locale
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from yolov8.deployment.isolated_install.models import (
    IsolatedInstallReport,
    IsolatedInstallSettings,
)
from yolov8.simulation.executor import terminate_process_tree


class IsolatedInstallVerificationError(RuntimeError):
    """Raised when installation or the installed GUI probe fails."""


@dataclass(frozen=True)
class IsolatedInstallVerificationResult:
    report: IsolatedInstallReport
    target_root: Path
    launcher_path: Path
    install_output: str
    probe_output: str


@dataclass(frozen=True)
class _ProcessResult:
    returncode: int
    output: str


def _trim_output(output: str, settings: IsolatedInstallSettings) -> str:
    return output.strip()[-settings.output_max_chars :]


def _run_process(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str] | None,
    timeout_seconds: float,
    settings: IsolatedInstallSettings,
) -> _ProcessResult:
    creation_flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0
    process = subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding=locale.getpreferredencoding(False),
        errors="replace",
        creationflags=creation_flags,
    )
    try:
        output, _ = process.communicate(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        terminate_process_tree(process, settings.terminate_timeout_seconds)
        output, _ = process.communicate()
        raise IsolatedInstallVerificationError(
            f"Process timed out: {subprocess.list2cmdline(command)}\n{_trim_output(output, settings)}"
        )
    return _ProcessResult(process.returncode, _trim_output(output, settings))


def _prepare_target_root(target_root: Path, settings: IsolatedInstallSettings) -> tuple[Path, Path]:
    root = target_root.expanduser().resolve()
    if root.exists() and any(root.iterdir()):
        raise IsolatedInstallVerificationError(f"Isolated target must be empty: {root}")
    root.mkdir(parents=True, exist_ok=True)
    site_packages = root / settings.site_packages_directory
    runtime = root / settings.runtime_directory
    site_packages.mkdir()
    runtime.mkdir()
    return site_packages, runtime


def _probe_environment(site_packages: Path, settings: IsolatedInstallSettings) -> dict[str, str]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(site_packages)
    environment["PYTHONNOUSERSITE"] = "1"
    environment["QT_QPA_PLATFORM"] = settings.qt_platform
    environment["YOLOV8_DISABLE_AUTO_INSTALL"] = "1" if settings.disable_auto_install else "0"
    environment["YOLOV8_ENABLE_SYSTEM_TRAY"] = "1" if settings.enable_system_tray else "0"
    return environment


def _find_gui_launcher(site_packages: Path, settings: IsolatedInstallSettings) -> Path:
    launcher_name = settings.required_gui_entrypoint
    candidates = []
    for directory_name in ("bin", "Scripts"):
        directory = site_packages / directory_name
        if directory.is_dir():
            candidates.extend(path for path in directory.glob(f"{launcher_name}*") if path.is_file())
    if not candidates:
        raise IsolatedInstallVerificationError(f"pip did not install GUI launcher: {launcher_name}")
    return sorted(candidates, key=lambda path: (len(path.name), path.name.casefold()))[0]


def _verify_in_target(
    wheel_path: Path,
    python_executable: Path,
    target_root: Path,
    settings: IsolatedInstallSettings,
) -> IsolatedInstallVerificationResult:
    wheel = wheel_path.expanduser().resolve()
    python = python_executable.expanduser().resolve()
    if not wheel.is_file() or wheel.suffix.casefold() != ".whl":
        raise IsolatedInstallVerificationError(f"Wheel does not exist: {wheel}")
    if not python.is_file():
        raise IsolatedInstallVerificationError(f"Python executable does not exist: {python}")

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
        raise IsolatedInstallVerificationError(f"Wheel installation failed:\n{install.output}")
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
    if not report_path.is_file():
        raise IsolatedInstallVerificationError(f"Installed probe did not create a report:\n{probe.output}")
    try:
        report = IsolatedInstallReport.from_dict(json.loads(report_path.read_text(encoding="utf-8")))
        report.validate(site_packages, settings)
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        raise IsolatedInstallVerificationError(f"Installed probe failed: {exc}\n{probe.output}") from exc
    if probe.returncode != 0:
        raise IsolatedInstallVerificationError(f"Installed probe exited with {probe.returncode}:\n{probe.output}")
    return IsolatedInstallVerificationResult(
        report,
        target_root.resolve(),
        launcher_path,
        install.output,
        probe.output,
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
    if target_root is not None:
        return _verify_in_target(
            Path(wheel_path),
            Path(python_executable),
            Path(target_root),
            resolved_settings,
        )
    with TemporaryDirectory(prefix=resolved_settings.temporary_prefix) as temporary_root:
        return _verify_in_target(
            Path(wheel_path),
            Path(python_executable),
            Path(temporary_root),
            resolved_settings,
        )


__all__ = [
    "IsolatedInstallVerificationError",
    "IsolatedInstallVerificationResult",
    "verify_isolated_install",
]
