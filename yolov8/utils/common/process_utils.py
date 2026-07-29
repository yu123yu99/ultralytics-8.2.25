"""Helpers for resolving subprocess executables before launch."""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import psutil


def resolve_executable(
    command: str, *, windows_system_subdir: str | None = None
) -> str:
    """Return an absolute executable path or fail before launching a process."""
    executable = Path(command).expanduser()
    if executable.is_absolute():
        if executable.is_file():
            return str(executable.resolve())
        raise FileNotFoundError(f"executable does not exist: {executable}")

    if sys.platform == "win32" and windows_system_subdir is not None:
        system_root = os.environ.get("SYSTEMROOT", "").strip()
        if not system_root:
            raise FileNotFoundError("SystemRoot is not defined")
        filename = command if Path(command).suffix else f"{command}.exe"
        candidate = Path(system_root) / windows_system_subdir / filename
        if candidate.is_file():
            return str(candidate.resolve())
        raise FileNotFoundError(
            f"Windows system executable does not exist: {candidate}"
        )

    resolved = shutil.which(command)
    if resolved:
        return str(Path(resolved).resolve())
    raise FileNotFoundError(f"executable was not found on PATH: {command}")


def split_command_line(command_line: str) -> list[str]:
    """Split a command line without invoking a shell, including Windows quotes."""
    if sys.platform == "win32":
        parts = shlex.split(command_line, posix=False)
        return [
            part[1:-1]
            if len(part) >= 2 and part[0] == part[-1] == '"'
            else part
            for part in parts
        ]
    return shlex.split(command_line)


def prepare_subprocess_command(command: str | Sequence[str]) -> list[str]:
    """Normalize argv and resolve its executable to an absolute path."""
    if isinstance(command, bytes):
        raise TypeError("subprocess command must not be bytes")
    if isinstance(command, str):
        arguments = split_command_line(command)
    elif isinstance(command, Sequence):
        arguments = [os.fspath(argument) for argument in command]
    else:
        raise TypeError("subprocess command must be a string or argument sequence")
    if not arguments or not arguments[0].strip():
        raise ValueError("subprocess command is empty")
    if any("\0" in argument for argument in arguments):
        raise ValueError("subprocess arguments must not contain null bytes")
    arguments[0] = resolve_executable(arguments[0])
    return arguments


def terminate_process_tree(
    process: subprocess.Popen, timeout_seconds: float
) -> None:
    """Terminate a process and every descendant it owns, then kill survivors."""
    try:
        root = psutil.Process(process.pid)
        descendants = root.children(recursive=True)
    except psutil.NoSuchProcess:
        return
    except psutil.AccessDenied:
        process.terminate()
        try:
            process.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=timeout_seconds)
        return

    targets = [*reversed(descendants), root]
    for target in targets:
        try:
            target.terminate()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    _, alive = psutil.wait_procs(targets, timeout=timeout_seconds)
    for target in alive:
        try:
            target.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    if alive:
        psutil.wait_procs(alive, timeout=timeout_seconds)
    try:
        process.wait(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=timeout_seconds)


__all__ = [
    "prepare_subprocess_command",
    "resolve_executable",
    "split_command_line",
    "terminate_process_tree",
]
