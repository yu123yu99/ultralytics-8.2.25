#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cancellable subprocess execution for PP-YOLOE runtime preparation."""
from __future__ import annotations

from dataclasses import dataclass
import locale
import os
from pathlib import Path
import subprocess
import time
from typing import Callable, Mapping, Sequence

from yolov8.simulation.executor import terminate_process_tree


class PPYOLOEPreparationCancelled(RuntimeError):
    """Raised after a cooperative preparation cancellation."""


class PPYOLOECommandError(RuntimeError):
    def __init__(self, command: Sequence[str], returncode: int, output: str) -> None:
        self.command = tuple(command)
        self.returncode = int(returncode)
        self.output = output
        super().__init__(output or f"命令退出码异常：{returncode}")


@dataclass(frozen=True, slots=True)
class PPYOLOECommandResult:
    returncode: int
    output: str


class PPYOLOECommandRunner:
    def __init__(
        self,
        *,
        poll_interval_seconds: float,
        terminate_timeout_seconds: float,
        popen_factory: Callable[..., subprocess.Popen] = subprocess.Popen,
        terminate_tree: Callable[[subprocess.Popen, float], None] = terminate_process_tree,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.poll_interval_seconds = float(poll_interval_seconds)
        self.terminate_timeout_seconds = float(terminate_timeout_seconds)
        self._popen_factory = popen_factory
        self._terminate_tree = terminate_tree
        self._monotonic = monotonic

    def run(
        self,
        command: Sequence[str],
        *,
        cwd: str | Path,
        timeout_seconds: float,
        is_cancelled: Callable[[], bool] | None = None,
        on_step: Callable[[str], None] | None = None,
        env: Mapping[str, str] | None = None,
        check: bool = True,
    ) -> PPYOLOECommandResult:
        cancel_check = is_cancelled or (lambda: False)
        command_parts = [str(item) for item in command]
        if cancel_check():
            raise PPYOLOEPreparationCancelled("PP-YOLOE 准备已取消")
        if on_step is not None:
            on_step(f"执行命令：{' '.join(command_parts)}")

        process_env = os.environ.copy()
        if env:
            process_env.update({str(key): str(value) for key, value in env.items()})
        creation_flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0
        process = self._popen_factory(
            command_parts,
            cwd=str(cwd),
            env=process_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding=locale.getpreferredencoding(False),
            errors="replace",
            creationflags=creation_flags,
        )
        deadline = self._monotonic() + float(timeout_seconds)
        output = ""
        while True:
            if cancel_check():
                self._terminate_tree(process, self.terminate_timeout_seconds)
                output, _ = process.communicate()
                raise PPYOLOEPreparationCancelled("PP-YOLOE 准备已取消")
            remaining = deadline - self._monotonic()
            if remaining <= 0:
                self._terminate_tree(process, self.terminate_timeout_seconds)
                output, _ = process.communicate()
                raise TimeoutError(f"PP-YOLOE 命令执行超时（{timeout_seconds:g} 秒）：{' '.join(command_parts)}")
            try:
                output, _ = process.communicate(timeout=min(self.poll_interval_seconds, remaining))
                break
            except subprocess.TimeoutExpired:
                continue

        result = PPYOLOECommandResult(process.returncode, str(output or "").strip())
        if check and result.returncode != 0:
            raise PPYOLOECommandError(command_parts, result.returncode, result.output)
        return result


__all__ = [
    "PPYOLOECommandError",
    "PPYOLOECommandResult",
    "PPYOLOECommandRunner",
    "PPYOLOEPreparationCancelled",
]
