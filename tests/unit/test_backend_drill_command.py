from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

import pytest

from yolov8.commands import backend_drill
from yolov8.commands.backend_drill import BackendDrillCommand
from yolov8.simulation.backend_degradation_drill import (
    BackendDegradationDrillCheck,
    BackendDegradationDrillReport,
)


def _report(*, passed: bool) -> BackendDegradationDrillReport:
    return BackendDegradationDrillReport(
        passed=passed,
        production_candidate={"backend": "pytorch", "device": "cuda:0"},
        emergency_candidate={"backend": "openvino", "device": "cpu"},
        thresholds={
            "degraded_alert_after_sec": 120.0,
            "alert_cooldown_sec": 900.0,
            "recovery_failure_threshold": 3,
        },
        degraded_status={"degraded": True},
        recovered_status={"degraded": False},
        degraded_metrics={"degraded_engine_count": 1},
        recovered_metrics={"degraded_engine_count": 0},
        events=({}, {}, {}),
        notifications=({}, {}, {}),
        checks=(
            BackendDegradationDrillCheck(
                name="scenario",
                passed=passed,
                detail="test",
            ),
        ),
        safety={"model_loaded": False},
    )


def _command() -> BackendDrillCommand:
    return object.__new__(BackendDrillCommand)


def test_backend_drill_command_emits_json_and_success_exit(
    monkeypatch,
    capsys,
) -> None:
    monkeypatch.setattr(backend_drill, "get_config", lambda _path: object())
    monkeypatch.setattr(
        backend_drill,
        "run_backend_degradation_drill",
        lambda _config: _report(passed=True),
    )

    result = _command().execute(argparse.Namespace(config="config.yaml", json=True))

    payload = json.loads(capsys.readouterr().out)
    assert result == 0
    assert payload["passed"] is True
    assert payload["checks"][0]["name"] == "scenario"


def test_backend_drill_command_returns_failure_for_failed_check(
    monkeypatch,
    capsys,
) -> None:
    monkeypatch.setattr(backend_drill, "get_config", lambda _path: object())
    monkeypatch.setattr(
        backend_drill,
        "run_backend_degradation_drill",
        lambda _config: _report(passed=False),
    )

    result = _command().execute(argparse.Namespace(config="config.yaml", json=False))

    output = capsys.readouterr().out
    assert result == 1
    assert "FAIL" in output
    assert "未加载模型" in output


def test_backend_drill_command_reports_configuration_error(
    monkeypatch,
    capsys,
) -> None:
    monkeypatch.setattr(backend_drill, "get_config", lambda _path: object())
    monkeypatch.setattr(
        backend_drill,
        "run_backend_degradation_drill",
        lambda _config: (_ for _ in ()).throw(ValueError("invalid policy")),
    )

    result = _command().execute(argparse.Namespace(config="config.yaml", json=True))

    payload = json.loads(capsys.readouterr().out)
    assert result == 1
    assert payload["passed"] is False
    assert payload["error"] == "invalid policy"


def test_backend_drill_command_dispatches_real_mode(
    monkeypatch,
    capsys,
) -> None:
    config = object()
    monkeypatch.setattr(backend_drill, "get_config", lambda _path: config)
    monkeypatch.setattr(
        backend_drill,
        "run_backend_degradation_drill",
        lambda _config: (_ for _ in ()).throw(
            AssertionError("simulation runner must not be called")
        ),
    )
    monkeypatch.setattr(
        backend_drill,
        "run_real_backend_failover_drill",
        lambda received: (
            SimpleNamespace(
                passed=True,
                as_dict=lambda: {"mode": "real", "passed": True},
            )
            if received is config
            else pytest.fail("real runner received the wrong config")
        ),
    )

    result = _command().execute(
        argparse.Namespace(config="config.yaml", json=True, real=True)
    )

    payload = json.loads(capsys.readouterr().out)
    assert result == 0
    assert payload == {"mode": "real", "passed": True}


def test_backend_drill_command_dispatches_real_soak_mode(
    monkeypatch,
    capsys,
) -> None:
    config = object()
    monkeypatch.setattr(backend_drill, "get_config", lambda _path: config)
    monkeypatch.setattr(
        backend_drill,
        "run_backend_failover_soak",
        lambda received: (
            SimpleNamespace(
                passed=True,
                as_dict=lambda: {"mode": "real_soak", "passed": True},
            )
            if received is config
            else pytest.fail("soak runner received the wrong config")
        ),
    )

    result = _command().execute(
        argparse.Namespace(
            config="config.yaml",
            json=True,
            real=True,
            soak=True,
        )
    )

    payload = json.loads(capsys.readouterr().out)
    assert result == 0
    assert payload == {"mode": "real_soak", "passed": True}


def test_backend_drill_command_requires_real_for_soak(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        backend_drill,
        "get_config",
        lambda _path: pytest.fail("config must not load for invalid mode"),
    )

    result = _command().execute(
        argparse.Namespace(
            config="config.yaml",
            json=True,
            real=False,
            soak=True,
        )
    )

    payload = json.loads(capsys.readouterr().out)
    assert result == 1
    assert payload["mode"] == "real_soak"
    assert payload["error"] == "--soak requires --real"


def test_backend_drill_command_dispatches_real_video_soak_mode(
    monkeypatch,
    capsys,
) -> None:
    config = object()
    monkeypatch.setattr(backend_drill, "get_config", lambda _path: config)
    monkeypatch.setattr(
        backend_drill,
        "run_video_backend_failover_soak",
        lambda received: (
            SimpleNamespace(
                passed=True,
                as_dict=lambda: {"mode": "real_video_soak", "passed": True},
            )
            if received is config
            else pytest.fail("video soak runner received the wrong config")
        ),
    )

    result = _command().execute(
        argparse.Namespace(
            config="config.yaml",
            json=True,
            real=True,
            soak=True,
            video=True,
        )
    )

    payload = json.loads(capsys.readouterr().out)
    assert result == 0
    assert payload == {"mode": "real_video_soak", "passed": True}


def test_backend_drill_command_requires_real_soak_for_video(
    monkeypatch,
    capsys,
) -> None:
    monkeypatch.setattr(
        backend_drill,
        "get_config",
        lambda _path: pytest.fail("config must not load for invalid video mode"),
    )

    result = _command().execute(
        argparse.Namespace(
            config="config.yaml",
            json=True,
            real=True,
            soak=False,
            video=True,
        )
    )

    payload = json.loads(capsys.readouterr().out)
    assert result == 1
    assert payload["mode"] == "real_video_soak"
    assert payload["error"] == "--video requires --real --soak"


def test_backend_drill_command_dispatches_rtsp_combined_soak_mode(
    monkeypatch,
    capsys,
) -> None:
    config = object()
    monkeypatch.setattr(backend_drill, "get_config", lambda _path: config)
    monkeypatch.setattr(
        backend_drill,
        "run_rtsp_backend_failover_soak",
        lambda received: (
            SimpleNamespace(
                passed=True,
                as_dict=lambda: {
                    "mode": "real_rtsp_backend_soak",
                    "passed": True,
                },
            )
            if received is config
            else pytest.fail("RTSP soak runner received the wrong config")
        ),
    )

    result = _command().execute(
        argparse.Namespace(
            config="config.yaml",
            json=True,
            real=True,
            soak=True,
            video=False,
            rtsp=True,
        )
    )

    payload = json.loads(capsys.readouterr().out)
    assert result == 0
    assert payload == {"mode": "real_rtsp_backend_soak", "passed": True}


def test_backend_drill_command_requires_real_soak_for_rtsp(
    monkeypatch,
    capsys,
) -> None:
    monkeypatch.setattr(
        backend_drill,
        "get_config",
        lambda _path: pytest.fail("config must not load for invalid RTSP mode"),
    )

    result = _command().execute(
        argparse.Namespace(
            config="config.yaml",
            json=True,
            real=True,
            soak=False,
            video=False,
            rtsp=True,
        )
    )

    payload = json.loads(capsys.readouterr().out)
    assert result == 1
    assert payload["mode"] == "real_rtsp_backend_soak"
    assert payload["error"] == "--rtsp requires --real --soak"
    assert payload["safety"]["external_network_accessed"] is False


def test_backend_drill_command_rejects_rtsp_and_video_together(
    monkeypatch,
    capsys,
) -> None:
    monkeypatch.setattr(
        backend_drill,
        "get_config",
        lambda _path: pytest.fail("config must not load for conflicting modes"),
    )

    result = _command().execute(
        argparse.Namespace(
            config="config.yaml",
            json=True,
            real=True,
            soak=True,
            video=True,
            rtsp=True,
        )
    )

    payload = json.loads(capsys.readouterr().out)
    assert result == 1
    assert payload["error"] == "--rtsp and --video are mutually exclusive"


def test_backend_drill_command_dispatches_multistream_rtsp_mode(
    monkeypatch,
    capsys,
) -> None:
    config = object()
    monkeypatch.setattr(backend_drill, "get_config", lambda _path: config)
    monkeypatch.setattr(
        backend_drill,
        "run_multistream_rtsp_backend_failover_soak",
        lambda received: (
            SimpleNamespace(
                passed=True,
                as_dict=lambda: {
                    "mode": "real_multistream_rtsp_backend_soak",
                    "passed": True,
                },
            )
            if received is config
            else pytest.fail("multi-stream runner received the wrong config")
        ),
    )

    result = _command().execute(
        argparse.Namespace(
            config="config.yaml",
            json=True,
            real=True,
            soak=True,
            video=False,
            rtsp=True,
            multi_stream=True,
        )
    )

    payload = json.loads(capsys.readouterr().out)
    assert result == 0
    assert payload["mode"] == "real_multistream_rtsp_backend_soak"


def test_backend_drill_command_requires_rtsp_for_multistream(
    monkeypatch,
    capsys,
) -> None:
    monkeypatch.setattr(
        backend_drill,
        "get_config",
        lambda _path: pytest.fail("config must not load for invalid mode"),
    )

    result = _command().execute(
        argparse.Namespace(
            config="config.yaml",
            json=True,
            real=True,
            soak=True,
            video=False,
            rtsp=False,
            multi_stream=True,
        )
    )

    payload = json.loads(capsys.readouterr().out)
    assert result == 1
    assert payload["mode"] == "real_multistream_rtsp_backend_soak"
    assert payload["error"] == "--multi-stream requires --rtsp"
