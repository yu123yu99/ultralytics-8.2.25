#!/usr/bin/env python3
"""Shared-memory frame protocol used by the RTSP manager and capture worker."""
from __future__ import annotations

import struct
import time
from typing import Any, Optional

SHM_HEADER_SIZE = 64
SHM_SEQUENCE_FORMAT = ">Q"
SHM_SEQUENCE_GUARD_OFFSET = struct.calcsize(SHM_SEQUENCE_FORMAT)
SHM_SEQUENCE_MASK = (1 << 64) - 1
SHM_PAYLOAD_FORMAT = ">iiiid"
SHM_PAYLOAD_OFFSET = SHM_SEQUENCE_GUARD_OFFSET * 2
SHM_READ_ATTEMPTS = 3


def initialize_shm_buffer(buffer: Any) -> None:
    struct.pack_into(SHM_SEQUENCE_FORMAT, buffer, 0, 0)
    struct.pack_into(
        SHM_SEQUENCE_FORMAT,
        buffer,
        SHM_SEQUENCE_GUARD_OFFSET,
        SHM_SEQUENCE_MASK,
    )
    struct.pack_into(
        SHM_PAYLOAD_FORMAT,
        buffer,
        SHM_PAYLOAD_OFFSET,
        0,
        0,
        0,
        0,
        0.0,
    )


def read_shm_commit(buffer: Any) -> tuple[int, int]:
    sequence = struct.unpack_from(SHM_SEQUENCE_FORMAT, buffer, 0)[0]
    guard = struct.unpack_from(
        SHM_SEQUENCE_FORMAT,
        buffer,
        SHM_SEQUENCE_GUARD_OFFSET,
    )[0]
    return sequence, guard


def is_valid_shm_commit(sequence: int, guard: int) -> bool:
    return guard == (sequence ^ SHM_SEQUENCE_MASK)


def read_shm_header(
    buffer: Any,
) -> Optional[tuple[int, int, int, int, float, int]]:
    """Read a consistent shared-memory header using a sequence lock."""
    for _ in range(SHM_READ_ATTEMPTS):
        sequence_before, guard_before = read_shm_commit(buffer)
        if (
            sequence_before == 0
            or sequence_before & 1
            or not is_valid_shm_commit(sequence_before, guard_before)
        ):
            continue
        frame_id, height, width, channels, timestamp = struct.unpack_from(
            SHM_PAYLOAD_FORMAT,
            buffer,
            SHM_PAYLOAD_OFFSET,
        )
        sequence_after, guard_after = read_shm_commit(buffer)
        if (
            sequence_before == sequence_after
            and guard_before == guard_after
            and not sequence_after & 1
            and is_valid_shm_commit(sequence_after, guard_after)
        ):
            return (
                frame_id,
                height,
                width,
                channels,
                timestamp,
                sequence_after,
            )
    return None


def write_shm_frame(buffer: Any, frame_id: int, frame: Any) -> None:
    """Publish one frame atomically from the reader's point of view."""
    height, width, channels = frame.shape
    sequence_writing = frame_id * 2 - 1
    struct.pack_into(SHM_SEQUENCE_FORMAT, buffer, 0, sequence_writing)
    struct.pack_into(
        SHM_SEQUENCE_FORMAT,
        buffer,
        SHM_SEQUENCE_GUARD_OFFSET,
        sequence_writing ^ SHM_SEQUENCE_MASK,
    )
    data = frame.tobytes()
    buffer[SHM_HEADER_SIZE : SHM_HEADER_SIZE + len(data)] = data
    struct.pack_into(
        SHM_PAYLOAD_FORMAT,
        buffer,
        SHM_PAYLOAD_OFFSET,
        frame_id,
        height,
        width,
        channels,
        time.monotonic(),
    )
    sequence_ready = sequence_writing + 1
    struct.pack_into(
        SHM_SEQUENCE_FORMAT,
        buffer,
        SHM_SEQUENCE_GUARD_OFFSET,
        sequence_ready ^ SHM_SEQUENCE_MASK,
    )
    struct.pack_into(SHM_SEQUENCE_FORMAT, buffer, 0, sequence_ready)


__all__ = [
    "SHM_HEADER_SIZE",
    "SHM_PAYLOAD_FORMAT",
    "SHM_PAYLOAD_OFFSET",
    "SHM_READ_ATTEMPTS",
    "SHM_SEQUENCE_FORMAT",
    "SHM_SEQUENCE_GUARD_OFFSET",
    "SHM_SEQUENCE_MASK",
    "initialize_shm_buffer",
    "is_valid_shm_commit",
    "read_shm_commit",
    "read_shm_header",
    "write_shm_frame",
]
