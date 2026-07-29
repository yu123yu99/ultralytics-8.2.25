import argparse
import json

from yolov8.commands import stream_check as stream_check_module
from yolov8.commands.stream_check import StreamCheckCommand
from yolov8.core.stream_source_validator import StreamValidationResult


class _Config:
    def get(self, key: str, default=None):
        return default


def test_stream_check_command_warns_when_no_targets(monkeypatch, capsys):
    monkeypatch.setattr(stream_check_module, "get_config", lambda _path: _Config())

    exit_code = StreamCheckCommand().execute(
        argparse.Namespace(
            config="config.yaml",
            source=[],
            timeout=None,
            min_frames=None,
            fps=None,
            soak_sec=None,
            json=True,
            self_test_rtsp=False,
            mediamtx_bin="",
            ffmpeg_bin="",
            fixture_image="",
            fixture_port=None,
            work_dir="",
        )
    )

    payload = json.loads(capsys.readouterr().out)
    assert exit_code == 1
    assert payload["summary"] == {"passed": 0, "failed": 0}
    assert "hardware_validation" in payload["error"]


def test_stream_check_command_validates_explicit_source(monkeypatch, capsys):
    calls = []

    def _fake_validate(source, **kwargs):
        calls.append((source, kwargs))
        return StreamValidationResult(
            source=str(source),
            label=kwargs["label"],
            ok=True,
            frames_seen=3,
            duration_sec=0.2,
        )

    monkeypatch.setattr(stream_check_module, "get_config", lambda _path: _Config())
    monkeypatch.setattr(stream_check_module, "validate_stream_source", _fake_validate)

    exit_code = StreamCheckCommand().execute(
        argparse.Namespace(
            config="config.yaml",
            source=["0"],
            timeout=1.5,
            min_frames=2,
            fps=15.0,
            soak_sec=0.4,
            json=False,
            self_test_rtsp=False,
            mediamtx_bin="",
            ffmpeg_bin="",
            fixture_image="",
            fixture_port=None,
            work_dir="",
        )
    )

    output = capsys.readouterr().out
    assert exit_code == 0
    assert calls[0][0] == "0"
    assert calls[0][1]["label"] == "source:1"
    assert calls[0][1]["timeout_sec"] == 1.5
    assert calls[0][1]["min_frames"] == 2
    assert calls[0][1]["fps_target"] == 15.0
    assert calls[0][1]["soak_sec"] == 0.4
    assert callable(calls[0][1]["manager_factory"])
    assert "[PASS] source:1" in output


def test_stream_check_command_runs_local_rtsp_self_test(monkeypatch, capsys):
    captured = {}

    def _fake_self_test(config):
        captured["config"] = config
        return StreamValidationResult(
            source="rtsp://127.0.0.1:18554/codex_rtsp_self_test",
            label="local-rtsp-fixture",
            ok=True,
            frames_seen=2,
            duration_sec=0.4,
        )

    monkeypatch.setattr(stream_check_module, "get_config", lambda _path: _Config())
    monkeypatch.setattr(stream_check_module, "run_local_rtsp_self_test", _fake_self_test)

    exit_code = StreamCheckCommand().execute(
        argparse.Namespace(
            config="config.yaml",
            source=[],
            timeout=3.0,
            min_frames=2,
            fps=15.0,
            soak_sec=0.5,
            json=True,
            self_test_rtsp=True,
            mediamtx_bin="D:/tools/mediamtx.exe",
            ffmpeg_bin="D:/tools/ffmpeg.exe",
            fixture_image="data/samples/bus.jpg",
            fixture_port=18570,
            work_dir="tests/pytest_tmp/self_test",
        )
    )

    payload = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert payload["summary"] == {"passed": 1, "failed": 0}
    assert captured["config"].mediamtx_bin == "D:/tools/mediamtx.exe"
    assert captured["config"].port == 18570
    assert captured["config"].soak_sec == 0.5


def test_stream_check_command_rejects_explicit_zero_timeout(monkeypatch, capsys):
    monkeypatch.setattr(stream_check_module, "get_config", lambda _path: _Config())

    exit_code = StreamCheckCommand().execute(
        argparse.Namespace(
            config="config.yaml",
            source=["0"],
            timeout=0,
            min_frames=1,
            fps=15.0,
            soak_sec=0.0,
            json=True,
            self_test_rtsp=False,
            mediamtx_bin="",
            ffmpeg_bin="",
            fixture_image="",
            fixture_port=None,
            work_dir="",
        )
    )

    payload = json.loads(capsys.readouterr().out)
    assert exit_code == 1
    assert "timeout_sec" in payload["error"]


def test_stream_check_command_rejects_soak_longer_than_timeout(
    monkeypatch,
    capsys,
):
    monkeypatch.setattr(stream_check_module, "get_config", lambda _path: _Config())

    exit_code = StreamCheckCommand().execute(
        argparse.Namespace(
            config="config.yaml",
            source=["0"],
            timeout=1.0,
            min_frames=1,
            fps=15.0,
            soak_sec=2.0,
            json=False,
            self_test_rtsp=False,
            mediamtx_bin="",
            ffmpeg_bin="",
            fixture_image="",
            fixture_port=None,
            work_dir="",
        )
    )

    assert exit_code == 1
    assert "soak_sec" in capsys.readouterr().out
