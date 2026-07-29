#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Runtime validation helpers for camera and RTSP sources."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from uuid import uuid4

from yolov8.core.rtsp_stream_manager import RTSPStreamManager


@dataclass(frozen=True)
class StreamValidationTarget:
    source: str
    label: str = ""


@dataclass(frozen=True)
class StreamValidationResult:
    source: str
    label: str
    ok: bool
    frames_seen: int
    duration_sec: float
    error: str = ""
    reconnect_count: int = 0


def classify_stream_source(source: object) -> str:
    text = str(source or "").strip()
    if text.isdigit():
        return "camera"
    lowered = text.lower()
    if lowered.startswith("rtsp://"):
        return "rtsp"
    if lowered.startswith(
        (
            "http://",
            "https://",
            "rtmp://",
            "rtmps://",
            "srt://",
            "udp://",
            "tcp://",
        )
    ):
        return "network"
    if text and Path(text).suffix:
        return "file"
    return "unknown"


def validate_stream_parameters(
    *,
    timeout_sec: float,
    min_frames: int,
    fps_target: float,
    soak_sec: float = 0.0,
) -> tuple[float, int, float, float]:
    """Normalize and validate stream-check timing and frame requirements."""
    timeout = float(timeout_sec)
    frames = int(min_frames)
    fps = float(fps_target)
    soak = float(soak_sec)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout_sec must be a finite positive number")
    if frames < 1:
        raise ValueError("min_frames must be at least 1")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps_target must be a finite positive number")
    if not math.isfinite(soak) or soak < 0:
        raise ValueError("soak_sec must be a finite non-negative number")
    if soak > timeout:
        raise ValueError("soak_sec must not exceed timeout_sec")
    return timeout, frames, fps, soak


def _as_list(value: object) -> list[str]:
    if value in (None, ""):
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(item).strip() for item in value if str(item).strip()]
    return [part.strip() for part in str(value).split(",") if part.strip()]


def collect_configured_stream_targets(config) -> list[StreamValidationTarget]:
    camera_sources = _as_list(config.get("hardware_validation.camera_sources", []))
    rtsp_urls = _as_list(config.get("hardware_validation.rtsp_urls", []))
    targets: list[StreamValidationTarget] = []
    targets.extend(StreamValidationTarget(source=source, label=f"camera:{source}") for source in camera_sources)
    targets.extend(StreamValidationTarget(source=url, label=f"rtsp:{index + 1}") for index, url in enumerate(rtsp_urls))
    return targets


def validate_stream_source(
    source: object,
    *,
    label: str = "",
    timeout_sec: float,
    min_frames: int,
    fps_target: float,
    soak_sec: float = 0.0,
    manager_factory: Callable[[], RTSPStreamManager] = RTSPStreamManager,
) -> StreamValidationResult:
    timeout_sec, min_frames, fps_target, soak_sec = validate_stream_parameters(
        timeout_sec=timeout_sec,
        min_frames=min_frames,
        fps_target=fps_target,
        soak_sec=soak_sec,
    )
    start = time.monotonic()
    channel_id = f"validate-{uuid4().hex[:8]}"
    manager = manager_factory()
    manager.add_stream(channel_id, source, label=label or classify_stream_source(source), fps_target=fps_target)
    started = manager.start_stream(channel_id)
    if not started:
        statuses = manager.get_status()
        status = statuses[0] if statuses else {}
        error = str(status.get("error_msg", "") or "stream did not start")
        reconnect_count = int(status.get("reconnect_count", 0) or 0)
        manager.stop_stream(channel_id)
        return StreamValidationResult(
            source=str(source),
            label=label,
            ok=False,
            frames_seen=0,
            duration_sec=round(time.monotonic() - start, 3),
            error=error,
            reconnect_count=reconnect_count,
        )

    frames_seen = 0
    error = ""
    reconnect_count = 0
    try:
        observation_sec = soak_sec
        deadline = start + timeout_sec
        while time.monotonic() < deadline:
            statuses = manager.get_status()
            status = statuses[0] if statuses else {}
            frames_seen = max(frames_seen, int(status.get("frame_count", 0) or 0))
            reconnect_count = max(reconnect_count, int(status.get("reconnect_count", 0) or 0))
            error = str(status.get("error_msg", "") or error)
            observed_for = time.monotonic() - start
            if frames_seen >= min_frames and observed_for >= observation_sec:
                break
            time.sleep(0.05)
    finally:
        manager.stop_stream(channel_id)
        statuses = manager.get_status()
        status = statuses[0] if statuses else {}
        frames_seen = max(frames_seen, int(status.get("frame_count", 0) or 0))
        reconnect_count = max(reconnect_count, int(status.get("reconnect_count", 0) or 0))
        error = str(status.get("error_msg", "") or error)

    duration = time.monotonic() - start
    ok = frames_seen >= min_frames
    if not ok and not error:
        error = f"timed out before receiving {min_frames} frame(s)"
    return StreamValidationResult(
        source=str(source),
        label=label,
        ok=ok,
        frames_seen=frames_seen,
        duration_sec=round(duration, 3),
        error=error,
        reconnect_count=reconnect_count,
    )


def validate_configured_stream_sources(
    config,
    *,
    manager_factory: Callable[[], RTSPStreamManager] | None = None,
) -> list[StreamValidationResult]:
    targets = collect_configured_stream_targets(config)
    if not targets:
        return []
    timeout_sec = float(config.get("hardware_validation.timeout_sec", 8.0))
    min_frames = int(config.get("hardware_validation.min_frames", 3))
    fps_target = float(config.get("hardware_validation.fps_target", 15.0))
    soak_sec = float(config.get("hardware_validation.soak_sec", 0.0))
    factory = manager_factory or (lambda: RTSPStreamManager(config))
    return [
        validate_stream_source(
            target.source,
            label=target.label,
            timeout_sec=timeout_sec,
            min_frames=min_frames,
            fps_target=fps_target,
            soak_sec=soak_sec,
            manager_factory=factory,
        )
        for target in targets
    ]


__all__ = [
    "StreamValidationResult",
    "StreamValidationTarget",
    "classify_stream_source",
    "collect_configured_stream_targets",
    "validate_stream_parameters",
    "validate_configured_stream_sources",
    "validate_stream_source",
]
