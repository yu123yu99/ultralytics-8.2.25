from pathlib import Path
import socket

import pytest

from yolov8.core.local_rtsp_fixture import (
    LocalRTSPFixtureConfig,
    resolve_ffmpeg_binary,
    resolve_mediamtx_binary,
    run_local_rtsp_self_test,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MEDIAMTX_BIN = Path(resolve_mediamtx_binary())


def test_local_rtsp_self_test_reports_missing_mediamtx(tmp_path):
    result = run_local_rtsp_self_test(
        LocalRTSPFixtureConfig(
            mediamtx_bin=str(tmp_path / "missing_mediamtx.exe"),
            source_image=str(PROJECT_ROOT / "data" / "samples" / "bus.jpg"),
            work_dir=str(tmp_path / "work"),
        )
    )

    assert result.ok is False
    assert "MediaMTX" in result.error


def test_resolve_ffmpeg_binary_uses_explicit_path():
    assert resolve_ffmpeg_binary("D:/tools/ffmpeg.exe") == "D:/tools/ffmpeg.exe"


def test_resolve_mediamtx_binary_uses_environment(monkeypatch, tmp_path):
    mediamtx = tmp_path / "mediamtx.exe"
    mediamtx.write_bytes(b"stub")
    monkeypatch.setenv("MEDIAMTX_BIN", str(mediamtx))

    assert resolve_mediamtx_binary() == str(mediamtx)


def test_local_rtsp_self_test_reads_real_rtsp_when_mediamtx_available(tmp_path):
    if not MEDIAMTX_BIN.is_file():
        pytest.skip("MediaMTX binary is not available for local RTSP integration smoke")

    result = run_local_rtsp_self_test(
        LocalRTSPFixtureConfig(
            mediamtx_bin=str(MEDIAMTX_BIN),
            source_image=str(PROJECT_ROOT / "data" / "samples" / "bus.jpg"),
            work_dir=str(tmp_path / "rtsp_self_test"),
            port=_free_tcp_port(),
            timeout_sec=10.0,
            min_frames=2,
            fps_target=15.0,
        )
    )

    assert result.ok is True
    assert result.frames_seen >= 2


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])
