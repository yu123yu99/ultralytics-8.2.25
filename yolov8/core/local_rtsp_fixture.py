#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local RTSP fixture runner for protocol-level stream validation."""
from __future__ import annotations

import shutil
import subprocess
import time
from dataclasses import dataclass
from os import environ
from pathlib import Path

import cv2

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


def run_local_rtsp_self_test(config: LocalRTSPFixtureConfig) -> StreamValidationResult:
    mediamtx = Path(resolve_mediamtx_binary(config.mediamtx_bin))
    if not mediamtx.is_file():
        return StreamValidationResult(
            source="local-rtsp-fixture",
            label="local-rtsp-fixture",
            ok=False,
            frames_seen=0,
            duration_sec=0.0,
            error=f"MediaMTX binary not found: {mediamtx}",
        )

    ffmpeg = resolve_ffmpeg_binary(config.ffmpeg_bin)
    if not ffmpeg or not Path(ffmpeg).is_file():
        return StreamValidationResult(
            source="local-rtsp-fixture",
            label="local-rtsp-fixture",
            ok=False,
            frames_seen=0,
            duration_sec=0.0,
            error="ffmpeg binary not found",
        )

    source_image = Path(config.source_image)
    if not source_image.is_file():
        return StreamValidationResult(
            source="local-rtsp-fixture",
            label="local-rtsp-fixture",
            ok=False,
            frames_seen=0,
            duration_sec=0.0,
            error=f"fixture image not found: {source_image}",
        )

    work_dir = Path(config.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    rtsp_url = f"rtsp://127.0.0.1:{int(config.port)}/codex_rtsp_self_test"
    mediamtx_config = work_dir / "mediamtx.yml"
    mediamtx_config.write_text(
        "\n".join(
            [
                "logLevel: warn",
                "rtsp: true",
                "rtspTransports: [tcp]",
                f"rtspAddress: :{int(config.port)}",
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
    fixture_video = _create_fixture_video(source_image, work_dir, config)

    server = None
    publisher = None
    try:
        server = subprocess.Popen(
            [str(mediamtx), str(mediamtx_config.resolve())],
            cwd=str(work_dir.resolve().parent),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(2.0)
        if server.poll() is not None:
            return StreamValidationResult(
                source=rtsp_url,
                label="local-rtsp-fixture",
                ok=False,
                frames_seen=0,
                duration_sec=0.0,
                error=f"MediaMTX exited with code {server.returncode}",
            )

        publisher = subprocess.Popen(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "warning",
                "-re",
                "-stream_loop",
                "-1",
                "-i",
                str(fixture_video.resolve()),
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-tune",
                "zerolatency",
                "-g",
                "8",
                "-keyint_min",
                "8",
                "-x264-params",
                "scenecut=0:repeat-headers=1",
                "-f",
                "rtsp",
                "-rtsp_transport",
                "tcp",
                rtsp_url,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(3.0)
        if publisher.poll() is not None:
            return StreamValidationResult(
                source=rtsp_url,
                label="local-rtsp-fixture",
                ok=False,
                frames_seen=0,
                duration_sec=0.0,
                error=f"ffmpeg publisher exited with code {publisher.returncode}",
            )
        return validate_stream_source(
            rtsp_url,
            label="local-rtsp-fixture",
            timeout_sec=config.timeout_sec,
            min_frames=config.min_frames,
            fps_target=config.fps_target,
            soak_sec=config.soak_sec,
        )
    finally:
        _stop_process(publisher)
        _stop_process(server)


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
    for _ in range(120):
        writer.write(frame)
    writer.release()
    return output


def _stop_process(process: subprocess.Popen | None) -> None:
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


__all__ = [
    "LocalRTSPFixtureConfig",
    "resolve_ffmpeg_binary",
    "resolve_mediamtx_binary",
    "run_local_rtsp_self_test",
]
