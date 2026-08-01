from __future__ import annotations

import pytest
from click.testing import CliRunner

import yolov8.cli as cli_module
from yolov8.cli import COMMANDS, main


def test_top_level_help_stays_at_top_level(capsys):
    assert main(["--help"]) == 0

    output = capsys.readouterr().out
    assert "Ultralytics YOLOv8" in output
    expected_choices = "{" + ",".join(sorted(COMMANDS)) + "}"
    assert expected_choices in output


def test_argparse_entrypoint_initializes_utf8_standard_streams(monkeypatch):
    calls = []
    monkeypatch.setattr(
        cli_module,
        "configure_utf8_standard_streams",
        lambda: calls.append("configured"),
    )

    assert cli_module.main(["--version"]) == 0
    assert calls == ["configured"]


def test_click_entrypoint_initializes_utf8_standard_streams(monkeypatch):
    calls = []
    monkeypatch.setattr(
        cli_module,
        "configure_utf8_standard_streams",
        lambda: calls.append("configured"),
    )

    result = CliRunner().invoke(cli_module.cli, [])

    assert result.exit_code == 0
    assert calls == ["configured"]


def test_train_help_is_dispatched_to_train_command(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["train", "--help"])

    output = capsys.readouterr().out
    assert exc_info.value.code == 0
    assert "--epochs" in output
    assert "--batch" in output


def test_doctor_help_is_dispatched_to_doctor_command(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["doctor", "--help"])

    output = capsys.readouterr().out
    assert exc_info.value.code == 0
    assert "--json" in output
    assert "--strict" in output
    assert "--core-only" in output
    assert "--artifact" in output
    assert "edge 后端" in output
    assert "后端降级演练" in output


def test_backend_benchmark_help_is_dispatched(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["benchmark-backends", "--help"])

    output = capsys.readouterr().out
    assert exc_info.value.code == 0
    assert "--artifact" in output
    assert "--image" in output
    assert "--reference" in output


def test_backend_drill_help_is_dispatched(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["backend-drill", "--help"])

    output = capsys.readouterr().out
    assert exc_info.value.code == 0
    assert "--config" in output
    assert "--json" in output
    assert "--real" in output
    assert "--soak" in output
    assert "--rtsp" in output
    assert "--multi-stream" in output
    assert "不训练" in output


def test_backend_drill_click_help_is_dispatched():
    result = CliRunner().invoke(cli_module.cli, ["backend-drill", "--help"])

    assert result.exit_code == 0
    assert "--config" in result.output
    assert "--json" in result.output
    assert "--real" in result.output
    assert "--soak" in result.output
    assert "--rtsp" in result.output
    assert "--multi-stream" in result.output
    assert "不训练" in result.output


def test_stream_check_help_is_dispatched_to_stream_check_command(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["stream-check", "--help"])

    output = capsys.readouterr().out
    assert exc_info.value.code == 0
    assert "--source" in output
    assert "--min-frames" in output
    assert "--self-test-rtsp" in output
