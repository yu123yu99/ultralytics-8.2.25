#!/usr/bin/env python3
"""Process adapter for the standalone RTSP capture worker."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


class RTSPCaptureProcess:
    """Expose a multiprocessing-like lifecycle over a lightweight subprocess."""

    def __init__(
        self,
        *,
        source: object,
        shm_name: str,
        shm_size: int,
        fps_target: float,
        gpu_decode: bool,
        static_image: bool,
        open_timeout_ms: int,
        read_timeout_ms: int,
        capture_options: str,
        buffer_size: int,
        loop_local_video: bool = False,
        **_unused,
    ) -> None:
        worker = Path(__file__).with_name("rtsp_capture_worker.py").resolve()
        self._command = [
            sys.executable,
            str(worker),
            "--source",
            str(source),
            "--shm-name",
            shm_name,
            "--shm-size",
            str(int(shm_size)),
            "--fps-target",
            str(float(fps_target)),
            "--open-timeout-ms",
            str(int(open_timeout_ms)),
            "--read-timeout-ms",
            str(int(read_timeout_ms)),
            "--capture-options",
            str(capture_options),
            "--buffer-size",
            str(int(buffer_size)),
        ]
        if gpu_decode:
            self._command.append("--gpu-decode")
        if static_image:
            self._command.append("--static-image")
        if loop_local_video:
            self._command.append("--loop-local-video")
        self._process: subprocess.Popen | None = None

    @property
    def pid(self) -> int | None:
        return self._process.pid if self._process is not None else None

    @property
    def exitcode(self) -> int | None:
        return self._process.poll() if self._process is not None else None

    def start(self) -> None:
        if self._process is not None:
            raise RuntimeError("RTSP capture worker has already been started")
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self._process = subprocess.Popen(  # noqa: S603 - fixed worker script
            self._command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
            creationflags=creation_flags,
        )

    def is_alive(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def terminate(self) -> None:
        if self.is_alive():
            self._process.terminate()

    def kill(self) -> None:
        if self.is_alive():
            self._process.kill()

    def join(self, timeout: float | None = None) -> None:
        if self._process is None:
            return
        try:
            self._process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return

    def close(self) -> None:
        if self.is_alive():
            raise RuntimeError("cannot close a running RTSP capture worker")
        self._process = None


__all__ = ["RTSPCaptureProcess"]
