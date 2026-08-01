"""Loopback fixture utilities for multi-stream RTSP acceptance."""

from __future__ import annotations

from ipaddress import ip_address
from pathlib import Path
import socket
from urllib.parse import urlparse


def allocate_loopback_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def is_loopback_url(url: str, expected_host: str) -> bool:
    parsed = urlparse(url)
    try:
        actual = ip_address(str(parsed.hostname or ""))
        expected = ip_address(expected_host)
    except ValueError:
        return False
    return bool(
        parsed.scheme.lower() == "rtsp"
        and parsed.port is not None
        and actual == expected
        and actual.is_loopback
    )


def cleanup_fixture_work_dir(work_dir: Path) -> bool:
    """Remove only the exact artifacts created in the dedicated run directory."""

    try:
        for name in ("rtsp_fixture.mp4", "mediamtx.yml"):
            artifact = (work_dir / name).resolve()
            if artifact.parent != work_dir:
                return False
            artifact.unlink(missing_ok=True)
        work_dir.rmdir()
    except OSError:
        return False
    return not work_dir.exists()


__all__ = [
    "allocate_loopback_port",
    "cleanup_fixture_work_dir",
    "is_loopback_url",
]
