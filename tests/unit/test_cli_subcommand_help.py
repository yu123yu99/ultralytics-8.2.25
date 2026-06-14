from __future__ import annotations

import pytest

from yolov8.cli import COMMANDS, main


def test_top_level_help_stays_at_top_level(capsys):
    assert main(["--help"]) == 0

    output = capsys.readouterr().out
    assert "Ultralytics YOLOv8" in output
    expected_choices = "{" + ",".join(sorted(COMMANDS)) + "}"
    assert expected_choices in output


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


def test_stream_check_help_is_dispatched_to_stream_check_command(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["stream-check", "--help"])

    output = capsys.readouterr().out
    assert exc_info.value.code == 0
    assert "--source" in output
    assert "--min-frames" in output
    assert "--self-test-rtsp" in output
