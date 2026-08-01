#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local RTSP fixture runner for protocol-level stream validation."""
from __future__ import annotations

import shutil
import socket
import subprocess
import time
from dataclasses import dataclass
from ipaddress import ip_address
from os import environ
from pathlib import Path

import cv2

from yolov8.core.rtsp_probe import rtsp_describe_status
from yolov8.core.stream_source_validator import StreamValidationResult, validate_stream_source


@dataclass(frozen=True)
class LocalRTSPFixtureConfig:
    mediamtx_bin: str
    ffmpeg_bin: str = ""
    source_image: str = "data/samples/bus.jpg"
    work_dir: str = "tests/pytest_tmp/local_rtsp_fixture"
    port: int = 18554
    timeout_sec: float = 10.0
    min_frames: int = 2
    fps_target: float = 15.0
    soak_sec: float = 0.0
    width: int = 320
    height: int = 240
    fixture_fps: float = 8.0
    stream_count: int = 1
    path_prefix: str = "codex_rtsp_self_test"
    server_ready_timeout_sec: float = 10.0
    publisher_ready_sec: float = 1.0
    publisher_ready_timeout_sec: float = 10.0
    publisher_probe_timeout_sec: float = 0.5
    publisher_probe_interval_sec: float = 0.1
    process_stop_timeout_sec: float = 5.0
    fixture_frame_count: int = 120
    keyframe_interval: int = 8
    bind_host: str = "127.0.0.1"


def resolve_ffmpeg_binary(explicit_path: str = "") -> str:
    """Resolve an ffmpeg binary from explicit path, PATH, or imageio-ffmpeg."""
    if explicit_path:
        return explicit_path
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return ""


def resolve_mediamtx_binary(explicit_path: str = "") -> str:
    """Resolve a MediaMTX binary from explicit path, environment, PATH, or local cache."""
    if explicit_path:
        return explicit_path
    candidates: list[str] = []
    env_path = environ.get("MEDIAMTX_BIN", "")
    if env_path:
        candidates.append(env_path)
    found = shutil.which("mediamtx")
    if found:
        candidates.append(found)
    local_app_data = environ.get("LOCALAPPDATA", "")
    if local_app_data:
        candidates.append(str(Path(local_app_data) / "YOLOv8" / "tools" / "mediamtx" / "mediamtx.exe"))
    for candidate in candidates:
        if Path(candidate).is_file():
            return candidate
    return explicit_path


class LocalRTSPFixtureError(RuntimeError):
    """Raised when the local RTSP protocol fixture cannot be started."""


class LocalRTSPFixture:
    """Manage a local MediaMTX server and one or more restartable publishers."""

    def __init__(self, config: LocalRTSPFixtureConfig) -> None:
        self.config = config
        self.work_dir = Path(config.work_dir)
        self._server: subprocess.Popen | None = None
        self._publishers: list[subprocess.Popen | None] = []
        self._fixture_video: Path | None = None
        self._mediamtx = Path(resolve_mediamtx_binary(config.mediamtx_bin))
        self._ffmpeg = Path(resolve_ffmpeg_binary(config.ffmpeg_bin))

    @property
    def urls(self) -> list[str]:
        return [self.stream_url(index) for index in range(self.config.stream_count)]

    @property
    def publisher_pids(self) -> list[int]:
        return [
            process.pid
            for process in self._publishers
            if process is not None and process.poll() is None
        ]

    @property
    def server_pid(self) -> int | None:
        if self._server is None or self._server.poll() is not None:
            return None
        return self._server.pid

    def stream_url(self, index: int) -> str:
        self._validate_index(index)
        suffix = "" if self.config.stream_count == 1 else f"_{index}"
        host = _format_url_host(self.config.bind_host)
        return (
            f"rtsp://{host}:{int(self.config.port)}/"
            f"{self.config.path_prefix}{suffix}"
        )

    def start(self) -> "LocalRTSPFixture":
        try:
            return self._start_resources()
        except Exception:
            self.stop()
            raise

    def _start_resources(self) -> "LocalRTSPFixture":
        self._validate_config()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        mediamtx_config = self.work_dir / "mediamtx.yml"
        mediamtx_config.write_text(
            "\n".join(
                [
                    "logLevel: warn",
                    "rtsp: true",
                    "rtspTransports: [tcp]",
                    (
                        "rtspAddress: "
                        f"{_format_bind_host(self.config.bind_host)}:"
                        f"{int(self.config.port)}"
                    ),
                    "rtmp: false",
                    "hls: false",
                    "webrtc: false",
                    "srt: false",
                    "paths:",
                    "  all:",
                    "    source: publisher",
                    "",
                ]
            ),
            encoding="ascii",
        )
        self._fixture_video = _create_fixture_video(
            Path(self.config.source_image),
            self.work_dir,
            self.config,
        )
        self._server = subprocess.Popen(  # noqa: S603 - validated MediaMTX binary
            [str(self._mediamtx), str(mediamtx_config.resolve())],
            cwd=str(self.work_dir.resolve().parent),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self._wait_for_server()
        self._publishers = [None] * self.config.stream_count
        for index in range(self.config.stream_count):
            self.start_publisher(index)
        return self

    def start_publisher(self, index: int) -> int:
        self._validate_index(index)
        if self._fixture_video is None:
            raise LocalRTSPFixtureError("RTSP fixture has not been started")
        current = self._publishers[index]
        if current is not None and current.poll() is None:
            return current.pid
        keyframe_interval = str(int(self.config.keyframe_interval))
        process = subprocess.Popen(  # noqa: S603 - validated FFmpeg binary
            [
                str(self._ffmpeg),
                "-hide_banner",
                "-loglevel",
                "warning",
                "-nostdin",
                "-re",
                "-stream_loop",
                "-1",
                "-i",
                str(self._fixture_video.resolve()),
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-tune",
                "zerolatency",
                "-g",
                keyframe_interval,
                "-keyint_min",
                keyframe_interval,
                "-x264-params",
                "scenecut=0:repeat-headers=1",
                "-f",
                "rtsp",
                "-rtsp_transport",
                "tcp",
                self.stream_url(index),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self._publishers[index] = process
        time.sleep(max(float(self.config.publisher_ready_sec), 0.0))
        self._wait_for_publisher(index, process)
        return process.pid

    def _wait_for_publisher(self, index: int, process: subprocess.Popen) -> None:
        deadline = time.monotonic() + float(
            self.config.publisher_ready_timeout_sec
        )
        stream_url = self.stream_url(index)
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise LocalRTSPFixtureError(
                    f"ffmpeg publisher {index} exited with code {process.returncode}"
                )
            if _rtsp_describe_ready(
                stream_url,
                timeout_sec=self.config.publisher_probe_timeout_sec,
            ):
                return
            time.sleep(float(self.config.publisher_probe_interval_sec))
        raise LocalRTSPFixtureError(
            f"ffmpeg publisher {index} was not visible at {stream_url} within "
            f"{self.config.publisher_ready_timeout_sec}s"
        )

    def stop_publisher(self, index: int) -> None:
        self._validate_index(index)
        _stop_process(
            self._publishers[index],
            timeout_sec=self.config.process_stop_timeout_sec,
        )
        self._publishers[index] = None

    def restart_publisher(self, index: int) -> int:
        self.stop_publisher(index)
        return self.start_publisher(index)

    def stop(self) -> None:
        for index in reversed(range(len(self._publishers))):
            self.stop_publisher(index)
        self._publishers = []
        _stop_process(
            self._server,
            timeout_sec=self.config.process_stop_timeout_sec,
        )
        self._server = None

    def __enter__(self) -> "LocalRTSPFixture":
        return self.start()

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        self.stop()
        return False

    def _validate_config(self) -> None:
        if not self._mediamtx.is_file():
            raise LocalRTSPFixtureError(
                f"MediaMTX binary not found: {self._mediamtx}"
            )
        if not self._ffmpeg.is_file():
            raise LocalRTSPFixtureError(f"ffmpeg binary not found: {self._ffmpeg}")
        if not Path(self.config.source_image).is_file():
            raise LocalRTSPFixtureError(
                f"fixture image not found: {self.config.source_image}"
            )
        if self.config.stream_count < 1:
            raise LocalRTSPFixtureError("stream_count must be at least 1")
        try:
            bind_address = ip_address(str(self.config.bind_host).strip())
        except ValueError as exc:
            raise LocalRTSPFixtureError(
                "bind_host must be a literal loopback IP address"
            ) from exc
        if not bind_address.is_loopback:
            raise LocalRTSPFixtureError("bind_host must be a loopback IP address")
        if not 1 <= int(self.config.port) <= 65535:
            raise LocalRTSPFixtureError("port must be between 1 and 65535")
        if float(self.config.server_ready_timeout_sec) <= 0:
            raise LocalRTSPFixtureError("server_ready_timeout_sec must be positive")
        if float(self.config.publisher_ready_sec) < 0:
            raise LocalRTSPFixtureError("publisher_ready_sec must be non-negative")
        if float(self.config.publisher_ready_timeout_sec) <= 0:
            raise LocalRTSPFixtureError("publisher_ready_timeout_sec must be positive")
        if float(self.config.publisher_probe_timeout_sec) <= 0:
            raise LocalRTSPFixtureError("publisher_probe_timeout_sec must be positive")
        if float(self.config.publisher_probe_interval_sec) < 0:
            raise LocalRTSPFixtureError(
                "publisher_probe_interval_sec must be non-negative"
            )

    def _validate_index(self, index: int) -> None:
        if not 0 <= index < self.config.stream_count:
            raise IndexError(f"publisher index out of range: {index}")

    def _wait_for_server(self) -> None:
        deadline = time.monotonic() + float(self.config.server_ready_timeout_sec)
        while time.monotonic() < deadline:
            if self._server is None or self._server.poll() is not None:
                return_code = self._server.returncode if self._server else "unknown"
                raise LocalRTSPFixtureError(
                    f"MediaMTX exited with code {return_code}"
                )
            try:
                with socket.create_connection(
                    (str(self.config.bind_host), int(self.config.port)),
                    timeout=0.25,
                ):
                    return
            except OSError:
                time.sleep(0.05)
        raise LocalRTSPFixtureError(
            f"MediaMTX did not listen on port {self.config.port} within "
            f"{self.config.server_ready_timeout_sec}s"
        )


def run_local_rtsp_self_test(config: LocalRTSPFixtureConfig) -> StreamValidationResult:
    fixture = LocalRTSPFixture(config)
    started_at = time.monotonic()
    try:
        fixture.start()
        return validate_stream_source(
            fixture.urls[0],
            label="local-rtsp-fixture",
            timeout_sec=config.timeout_sec,
            min_frames=config.min_frames,
            fps_target=config.fps_target,
            soak_sec=config.soak_sec,
        )
    except Exception as exc:
        return StreamValidationResult(
            source="local-rtsp-fixture",
            label="local-rtsp-fixture",
            ok=False,
            frames_seen=0,
            duration_sec=time.monotonic() - started_at,
            error=str(exc),
        )
    finally:
        fixture.stop()


def _rtsp_describe_ready(url: str, *, timeout_sec: float) -> bool:
    return rtsp_describe_status(url, timeout_sec=timeout_sec) == 200


def _format_url_host(host: str) -> str:
    normalized = str(host).strip()
    return f"[{normalized}]" if ":" in normalized else normalized


def _format_bind_host(host: str) -> str:
    return _format_url_host(host)


def _create_fixture_video(source_image: Path, work_dir: Path, config: LocalRTSPFixtureConfig) -> Path:
    frame = cv2.imread(str(source_image))
    if frame is None:
        raise RuntimeError(f"failed to read fixture image: {source_image}")
    frame = cv2.resize(frame, (int(config.width), int(config.height)))
    output = work_dir / "rtsp_fixture.mp4"
    writer = cv2.VideoWriter(
        str(output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(config.fixture_fps),
        (frame.shape[1], frame.shape[0]),
    )
    if not writer.isOpened():
        raise RuntimeError(f"failed to create fixture video: {output}")
    for _ in range(int(config.fixture_frame_count)):
        writer.write(frame)
    writer.release()
    return output


def _stop_process(process: subprocess.Popen | None, timeout_sec: float = 5.0) -> None:
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=max(float(timeout_sec), 0.1))
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=max(float(timeout_sec), 0.1))


__all__ = [
    "LocalRTSPFixtureConfig",
    "LocalRTSPFixture",
    "LocalRTSPFixtureError",
    "resolve_ffmpeg_binary",
    "resolve_mediamtx_binary",
    "run_local_rtsp_self_test",
]
