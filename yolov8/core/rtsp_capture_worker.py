#!/usr/bin/env python3
"""Lightweight standalone OpenCV capture worker.

This file is executed by path so Windows does not import the parent pytest,
Qt, Torch, Paddle, or TensorRT process state while starting an RTSP reader.
"""
from __future__ import annotations

import argparse
import math
import os
import time
from multiprocessing import resource_tracker
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from typing import Any, Sequence

import cv2

try:
    from .rtsp_shared_memory import SHM_HEADER_SIZE, write_shm_frame
except ImportError:
    from rtsp_shared_memory import SHM_HEADER_SIZE, write_shm_frame

_VIDEO_EXTENSIONS = frozenset(
    {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".webm", ".ts"}
)


def _is_local_video(source: object) -> bool:
    text = str(source).strip()
    return bool(
        text
        and not text.isdigit()
        and not text.lower().startswith(("rtsp://", "http://", "https://"))
        and Path(text).suffix.lower() in _VIDEO_EXTENSIONS
    )


def capture_interval(cap: Any, source: object, fps_target: float) -> float:
    fps = float(fps_target)
    if _is_local_video(source):
        source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if math.isfinite(source_fps) and source_fps > 0.0:
            fps = source_fps
    return 1.0 / max(fps, 1.0)


def advance_capture_deadline(previous: float, interval: float, now: float) -> float:
    deadline = previous + interval
    return now if deadline < now - interval else deadline


def _open_capture(args: argparse.Namespace) -> Any:
    source: object = int(args.source) if args.source.isdigit() else args.source
    params: list[int] = []
    if args.source.lower().startswith("rtsp://"):
        if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
            params.extend([cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, args.open_timeout_ms])
        if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
            params.extend([cv2.CAP_PROP_READ_TIMEOUT_MSEC, args.read_timeout_ms])
        previous_options = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS")
        if args.capture_options:
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = args.capture_options
        try:
            capture = (
                cv2.VideoCapture(source, cv2.CAP_FFMPEG, params)
                if params
                else cv2.VideoCapture(source, cv2.CAP_FFMPEG)
            )
        finally:
            if previous_options is None:
                os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
            else:
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = previous_options
    elif args.gpu_decode:
        capture = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
        capture.set(cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY)
    else:
        capture = cv2.VideoCapture(source)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, args.buffer_size)
    return capture


def _detach_from_resource_tracker(shm: SharedMemory) -> None:
    """Keep the standalone worker from unlinking parent-owned shared memory."""
    try:
        resource_tracker.unregister(shm._name, "shared_memory")
    except Exception:
        return


def run_capture_worker(args: argparse.Namespace) -> int:
    try:
        shm = SharedMemory(name=args.shm_name)
    except Exception:
        return 2
    _detach_from_resource_tracker(shm)

    capture = None
    try:
        if len(shm.buf) < SHM_HEADER_SIZE:
            return 5
        capture = _open_capture(args)
        if capture is None or not capture.isOpened():
            return 3

        frame_id = 0
        interval = capture_interval(capture, args.source, args.fps_target)
        next_frame_at = time.monotonic()
        while True:
            readable, frame = capture.read()
            if not readable or frame is None:
                if (
                    args.loop_local_video
                    and frame_id > 0
                    and _is_local_video(args.source)
                ):
                    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    readable, frame = capture.read()
                if not readable or frame is None:
                    return 0 if frame_id else 4
            if SHM_HEADER_SIZE + frame.nbytes > len(shm.buf):
                return 5
            frame_id += 1
            write_shm_frame(shm.buf, frame_id, frame)
            if args.static_image:
                return 0

            now = time.monotonic()
            next_frame_at = advance_capture_deadline(
                next_frame_at,
                interval,
                now,
            )
            sleep_seconds = next_frame_at - now
            if sleep_seconds > 0:
                time.sleep(sleep_seconds)
    except Exception:
        return 6
    finally:
        if capture is not None:
            capture.release()
        shm.close()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--source", required=True)
    parser.add_argument("--shm-name", required=True)
    parser.add_argument("--shm-size", type=int, required=True)
    parser.add_argument("--fps-target", type=float, required=True)
    parser.add_argument("--gpu-decode", action="store_true")
    parser.add_argument("--static-image", action="store_true")
    parser.add_argument("--loop-local-video", action="store_true")
    parser.add_argument("--open-timeout-ms", type=int, required=True)
    parser.add_argument("--read-timeout-ms", type=int, required=True)
    parser.add_argument("--capture-options", default="")
    parser.add_argument("--buffer-size", type=int, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    return run_capture_worker(_build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
