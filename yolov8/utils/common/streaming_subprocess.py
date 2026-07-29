"""Responsive line streaming and lifecycle control for external runtimes."""

from __future__ import annotations

from dataclasses import dataclass
import os
from queue import Empty, Queue
import subprocess
from threading import Thread
from typing import Any, Callable, Mapping, Sequence

from yolov8.utils.common.process_utils import (
    prepare_subprocess_command,
    terminate_process_tree,
)


_OUTPUT_COMPLETE = object()


class StreamingSubprocessCancelled(RuntimeError):
    """Raised after an external runtime and its descendants are stopped."""


@dataclass(frozen=True, slots=True)
class StreamingSubprocessSettings:
    poll_interval_seconds: float
    terminate_timeout_seconds: float

    def __post_init__(self) -> None:
        if self.poll_interval_seconds <= 0:
            raise ValueError("poll_interval_seconds must be positive")
        if self.terminate_timeout_seconds < 0:
            raise ValueError("terminate_timeout_seconds must not be negative")

    @classmethod
    def from_config(
        cls,
        config: Any,
        prefix: str = "external_runtime.subprocess",
    ) -> "StreamingSubprocessSettings":
        return cls(
            poll_interval_seconds=float(
                config.get(f"{prefix}.poll_interval_seconds")
            ),
            terminate_timeout_seconds=float(
                config.get(f"{prefix}.terminate_timeout_seconds")
            ),
        )


@dataclass(frozen=True, slots=True)
class StreamingSubprocessResult:
    returncode: int
    output: str


def _read_output(stream, output_queue: Queue) -> None:
    try:
        for raw_line in stream:
            output_queue.put(raw_line.rstrip("\r\n"))
    finally:
        output_queue.put(_OUTPUT_COMPLETE)


def run_streaming_subprocess(
    command: str | Sequence[str],
    *,
    cwd: str,
    env: Mapping[str, str],
    settings: StreamingSubprocessSettings,
    on_line: Callable[[str], None] | None = None,
    stop_check: Callable[[], bool] | None = None,
    cancelled_message: str,
    popen_factory: Callable[..., subprocess.Popen] = subprocess.Popen,
    terminate_tree: Callable[[subprocess.Popen, float], None] = (
        terminate_process_tree
    ),
) -> StreamingSubprocessResult:
    """Stream output without letting a silent process block cancellation checks."""
    arguments = prepare_subprocess_command(command)
    creation_flags = (
        getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        if os.name == "nt"
        else 0
    )
    process = popen_factory(
        arguments,
        cwd=cwd,
        env=dict(env),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        creationflags=creation_flags,
    )
    if process.stdout is None:
        terminate_tree(process, settings.terminate_timeout_seconds)
        raise RuntimeError("子进程标准输出管道初始化失败")

    output_queue: Queue = Queue()
    reader = Thread(
        target=_read_output,
        args=(process.stdout, output_queue),
        name=f"streaming-subprocess-{process.pid}",
        daemon=True,
    )
    reader.start()
    captured: list[str] = []
    output_complete = False

    try:
        while process.poll() is None or not output_complete:
            if (
                process.poll() is None
                and stop_check is not None
                and stop_check()
            ):
                terminate_tree(process, settings.terminate_timeout_seconds)
                raise StreamingSubprocessCancelled(cancelled_message)
            try:
                item = output_queue.get(
                    timeout=settings.poll_interval_seconds
                )
            except Empty:
                continue
            if item is _OUTPUT_COMPLETE:
                output_complete = True
                continue
            line = str(item)
            captured.append(line)
            if on_line is not None:
                on_line(line)
        returncode = int(process.wait())
    finally:
        if process.poll() is None:
            terminate_tree(process, settings.terminate_timeout_seconds)
        reader.join(timeout=settings.terminate_timeout_seconds)
        process.stdout.close()

    return StreamingSubprocessResult(
        returncode=returncode,
        output="\n".join(captured),
    )


__all__ = [
    "StreamingSubprocessCancelled",
    "StreamingSubprocessResult",
    "StreamingSubprocessSettings",
    "run_streaming_subprocess",
]
