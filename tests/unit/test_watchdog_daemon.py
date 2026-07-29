# -*- coding: utf-8 -*-
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch
import urllib.error

import pytest

from yolov8.api import watchdog_daemon
from yolov8.api.watchdog_daemon import (
    _kill_process_and_children,
    check_api_health,
    clean_port_occupation,
)

def test_check_api_health_success():
    mock_resp = MagicMock()
    mock_resp.status = 200
    mock_resp.__enter__.return_value = mock_resp
    with patch("urllib.request.urlopen", return_value=mock_resp) as mock_open:
        assert check_api_health("http://fakeurl/health", timeout=1.0) is True
        mock_open.assert_called_once()


def test_check_api_health_http_error():
    with patch("urllib.request.urlopen", side_effect=urllib.error.HTTPError("url", 500, "Internal Error", {}, None)):
        assert check_api_health("http://fakeurl/health", timeout=1.0) is False


def test_check_api_health_timeout():
    with patch("urllib.request.urlopen", side_effect=TimeoutError("Connection timed out")):
        assert check_api_health("http://fakeurl/health", timeout=1.0) is False


def test_kill_process():
    with patch("subprocess.run") as mock_run:
        _kill_process_and_children(9999)
        mock_run.assert_called_once()
        args = mock_run.call_args[0][0]
        if sys.platform == "win32":
            assert Path(args[0]).stem.lower() == "taskkill"
            assert "9999" in args


def test_kill_process_rejects_non_positive_pid():
    with patch("subprocess.run") as mock_run, pytest.raises(ValueError, match="positive"):
        _kill_process_and_children(-1)

    mock_run.assert_not_called()


def test_clean_port_occupation():
    if sys.platform == "win32":
        mock_res = MagicMock()
        mock_res.returncode = 0
        mock_res.stdout = (
            "  TCP    127.0.0.1:55000        10.0.0.1:8000         ESTABLISHED     7777\n"
            "  TCP    127.0.0.1:8000         0.0.0.0:0             LISTENING       8888\n"
        )
        with patch("subprocess.run", return_value=mock_res) as mock_run:
            clean_port_occupation(8000)
            assert mock_run.call_count == 2
            args_kill = mock_run.call_args_list[1][0][0]
            assert Path(args_kill[0]).stem.lower() == "taskkill"
            assert "8888" in args_kill
            assert "7777" not in args_kill


def test_trigger_recovery_preserves_quoted_paths(tmp_path):
    script = tmp_path / "service with spaces" / "main.py"
    script.parent.mkdir()
    script.write_text("print('ok')", encoding="utf-8")
    restart_cmd = f'"{sys.executable}" "{script}" --flag'

    with patch.object(watchdog_daemon.subprocess, "Popen") as popen:
        watchdog_daemon.trigger_recovery("config.yaml", None, restart_cmd)

    command = popen.call_args.args[0]
    assert command[0] == str(Path(sys.executable).resolve())
    assert command[1:] == [str(script), "--flag"]


def test_trigger_recovery_uses_absolute_default_entrypoint():
    with patch.object(watchdog_daemon.subprocess, "Popen") as popen:
        watchdog_daemon.trigger_recovery("config.yaml", None, "")

    command = popen.call_args.args[0]
    assert Path(command[0]).is_absolute()
    assert Path(command[1]).is_absolute()
    assert Path(command[1]).name == "main.py"
    assert Path(command[1]).is_file()
