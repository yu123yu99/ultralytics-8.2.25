from pathlib import Path
import socket

import pytest

from yolov8.core.local_rtsp_fixture import (
    LocalRTSPFixture,
    LocalRTSPFixtureConfig,
    resolve_ffmpeg_binary,
    resolve_mediamtx_binary,
    run_local_rtsp_self_test,
)
from yolov8.core.stream_source_validator import validate_stream_source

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


def test_local_multistream_fixture_restarts_one_publisher_independently(tmp_path):
    if not MEDIAMTX_BIN.is_file():
        pytest.skip("MediaMTX binary is not available for local RTSP integration smoke")

    fixture = LocalRTSPFixture(
        LocalRTSPFixtureConfig(
            mediamtx_bin=str(MEDIAMTX_BIN),
            source_image=str(PROJECT_ROOT / "data" / "samples" / "bus.jpg"),
            work_dir=str(tmp_path / "rtsp_multi_fixture"),
            port=_free_tcp_port(),
            stream_count=2,
            publisher_ready_sec=0.5,
        )
    )
    with fixture:
        initial_pids = fixture.publisher_pids
        assert len(initial_pids) == 2
        results = [
            validate_stream_source(url, timeout_sec=10.0, min_frames=2, fps_target=15.0)
            for url in fixture.urls
        ]
        assert all(result.ok for result in results)

        unaffected_pid = fixture.publisher_pids[1]
        fixture.stop_publisher(0)
        assert fixture.publisher_pids == [unaffected_pid]
        restarted_pid = fixture.start_publisher(0)
        assert restarted_pid != initial_pids[0]
        assert unaffected_pid in fixture.publisher_pids

        recovered = validate_stream_source(
            fixture.urls[0],
            timeout_sec=10.0,
            min_frames=2,
            fps_target=15.0,
        )
        assert recovered.ok is True


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])
