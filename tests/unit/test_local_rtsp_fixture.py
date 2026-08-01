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
from yolov8.core import local_rtsp_fixture as fixture_module
from yolov8.core import rtsp_probe as rtsp_probe_module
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


def test_local_rtsp_fixture_uses_explicit_loopback_bind_address(tmp_path):
    fixture = LocalRTSPFixture(
        LocalRTSPFixtureConfig(
            mediamtx_bin=str(tmp_path / "mediamtx.exe"),
            bind_host="127.0.0.1",
            port=28554,
        )
    )

    assert fixture.stream_url(0) == (
        "rtsp://127.0.0.1:28554/codex_rtsp_self_test"
    )
    assert fixture_module._format_bind_host("127.0.0.1") == "127.0.0.1"


def test_local_rtsp_fixture_rejects_non_loopback_bind_address(tmp_path):
    mediamtx = tmp_path / "mediamtx.exe"
    ffmpeg = tmp_path / "ffmpeg.exe"
    source = tmp_path / "source.jpg"
    mediamtx.write_bytes(b"stub")
    ffmpeg.write_bytes(b"stub")
    source.write_bytes(b"stub")
    fixture = LocalRTSPFixture(
        LocalRTSPFixtureConfig(
            mediamtx_bin=str(mediamtx),
            ffmpeg_bin=str(ffmpeg),
            source_image=str(source),
            bind_host="0.0.0.0",
        )
    )

    with pytest.raises(
        fixture_module.LocalRTSPFixtureError,
        match="loopback",
    ):
        fixture._validate_config()


class _FakeRTSPSocket:
    def __init__(self, response: bytes):
        self.response = response
        self.request = b""

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def settimeout(self, _timeout):
        return None

    def sendall(self, request: bytes):
        self.request = request

    def recv(self, _size: int) -> bytes:
        return self.response


def test_rtsp_publisher_probe_requires_successful_describe(monkeypatch):
    responses = [
        b"RTSP/1.0 404 Not Found\r\nCSeq: 1\r\n\r\n",
        b"RTSP/1.0 200 OK\r\nCSeq: 1\r\n\r\n",
    ]
    sockets = []

    def connect(*_args, **_kwargs):
        sock = _FakeRTSPSocket(responses[len(sockets)])
        sockets.append(sock)
        return sock

    monkeypatch.setattr(rtsp_probe_module.socket, "create_connection", connect)
    url = "rtsp://127.0.0.1:18554/fixture"

    assert fixture_module._rtsp_describe_ready(url, timeout_sec=0.1) is False
    assert fixture_module._rtsp_describe_ready(url, timeout_sec=0.1) is True
    assert sockets[0].request.startswith(b"DESCRIBE rtsp://127.0.0.1:18554/fixture")


def test_wait_for_publisher_retries_until_stream_is_visible(monkeypatch, tmp_path):
    fixture = LocalRTSPFixture(
        LocalRTSPFixtureConfig(
            mediamtx_bin=str(tmp_path / "mediamtx.exe"),
            publisher_ready_sec=0.0,
            publisher_ready_timeout_sec=1.0,
            publisher_probe_interval_sec=0.0,
        )
    )
    ready = iter((False, False, True))
    monkeypatch.setattr(
        fixture_module,
        "_rtsp_describe_ready",
        lambda *_args, **_kwargs: next(ready),
    )

    class Process:
        returncode = None

        @staticmethod
        def poll():
            return None

    fixture._wait_for_publisher(0, Process())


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
