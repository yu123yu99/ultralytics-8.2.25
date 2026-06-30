# -*- coding: utf-8 -*-
import sys
import pytest
from unittest.mock import MagicMock, patch
import urllib.error
from yolov8.api.watchdog_daemon import check_api_health, _kill_process_and_children, clean_port_occupation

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
            assert "taskkill" in args
            assert "9999" in args


def test_clean_port_occupation():
    if sys.platform == "win32":
        mock_res = MagicMock()
        mock_res.stdout = "  TCP    127.0.0.1:8000         0.0.0.0:0              LISTENING       8888\n"
        with patch("subprocess.run", return_value=mock_res) as mock_run:
            clean_port_occupation(8000)
            assert mock_run.call_count == 2
            args_kill = mock_run.call_args_list[1][0][0]
            assert "taskkill" in args_kill
            assert "8888" in args_kill
