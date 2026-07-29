#!/usr/bin/env python3
"""Small RTSP control-plane probes shared by runtime and test fixtures."""
from __future__ import annotations

import socket
from urllib.parse import urlsplit

_EXPLICITLY_UNAVAILABLE_STATUSES = frozenset({404, 410, 453, 454, 503})


def rtsp_describe_status(url: str, *, timeout_sec: float) -> int | None:
    """Return the RTSP DESCRIBE status code, or None when no response is available."""
    parsed = urlsplit(url)
    if parsed.scheme.casefold() != "rtsp" or not parsed.hostname or not parsed.port:
        return None
    request = (
        f"DESCRIBE {url} RTSP/1.0\r\n"
        "CSeq: 1\r\n"
        "Accept: application/sdp\r\n"
        "User-Agent: yolov8-stream-probe\r\n\r\n"
    ).encode("ascii")
    try:
        with socket.create_connection(
            (parsed.hostname, parsed.port),
            timeout=float(timeout_sec),
        ) as connection:
            connection.settimeout(float(timeout_sec))
            connection.sendall(request)
            status_line = connection.recv(4096).split(b"\r\n", maxsplit=1)[0]
    except (OSError, UnicodeEncodeError):
        return None

    fields = status_line.split(maxsplit=2)
    if len(fields) < 2 or fields[0] != b"RTSP/1.0":
        return None
    try:
        return int(fields[1])
    except ValueError:
        return None


def rtsp_status_is_explicitly_unavailable(status_code: int | None) -> bool:
    """Identify responses that prove a stream path is not ready yet."""
    return status_code in _EXPLICITLY_UNAVAILABLE_STATUSES


__all__ = ["rtsp_describe_status", "rtsp_status_is_explicitly_unavailable"]
