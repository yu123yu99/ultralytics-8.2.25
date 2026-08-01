import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType
from unittest.mock import MagicMock, patch

import pytest
import yaml
import yolov8.api.watchdog_daemon as watchdog_daemon
from yolov8.apps.vlm_rule_engine import VLMRule, VLMRuleEngine
from yolov8.data.data_flywheel import DataFlywheel, FlywheelReport
from yolov8.vlm.llava_backend import LLaVABackend
from yolov8.vlm.vlm_schema import VLMRequest
from yolov8.commands.system import SystemCommand
from yolov8.server.api import APIServer
from yolov8.tools.system_profiler import SystemProfiler
from yolov8.utils.system.config_schema import ApiConfig, WatchdogConfig
from yolov8.utils.system.runtime_defaults import (
    resolve_api_health_url,
    resolve_api_port,
    resolve_watchdog_health_url,
)

import argparse


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class DictCfg:
    def __init__(self, values):
        self.values = dict(values)

    def get(self, key, default=None):
        if key in self.values:
            return self.values[key]
        current = self.values
        for part in str(key).split("."):
            if isinstance(current, dict) and part in current:
                current = current[part]
            else:
                return default
        return current


def test_data_flywheel_rejects_samples_when_vlm_router_init_fails(monkeypatch):
    router_module = ModuleType("yolov8.vlm.vlm_router")

    class FailingRouter:
        def __init__(self, cfg):
            raise RuntimeError("vlm unavailable")

    router_module.VLMRouter = FailingRouter
    monkeypatch.setitem(sys.modules, "yolov8.vlm.vlm_router", router_module)

    report = FlywheelReport()
    samples = [{"image_path": "sample.jpg", "label_path": "sample.txt"}]

    result = DataFlywheel(DictCfg({"active_learning.enable_vlm_verify": True}))._vlm_cross_verify(samples, report)

    assert result == []
    assert report.vlm_validated == 0
    assert report.vlm_rejected == 1
    assert any("vlm_unavailable" in error for error in report.errors)


def test_data_flywheel_rejects_sample_when_vlm_query_raises(monkeypatch):
    router_module = ModuleType("yolov8.vlm.vlm_router")

    class FailingRouter:
        def __init__(self, cfg):
            self.cfg = cfg

        def query(self, request):
            raise RuntimeError("vlm query failed")

    router_module.VLMRouter = FailingRouter
    schema_module = ModuleType("yolov8.vlm.vlm_schema")

    class FakeVLMRequest:
        def __init__(self, prompt):
            self.prompt = prompt

    schema_module.VLMRequest = FakeVLMRequest
    monkeypatch.setitem(sys.modules, "yolov8.vlm.vlm_router", router_module)
    monkeypatch.setitem(sys.modules, "yolov8.vlm.vlm_schema", schema_module)

    report = FlywheelReport()
    samples = [{"image_path": "sample.jpg", "label_path": "sample.txt"}]

    result = DataFlywheel(DictCfg({"active_learning.enable_vlm_verify": True}))._vlm_cross_verify(samples, report)

    assert result == []
    assert report.vlm_validated == 0
    assert report.vlm_rejected == 1
    assert any("vlm_query_error" in error for error in report.errors)


def test_llava_mock_response_is_not_reported_as_success():
    backend = LLaVABackend()
    backend.model = "MockLocalLLaVAInstance"
    backend.is_mocked = True

    with patch.object(backend, "load_model", return_value=None):
        response = backend.query(VLMRequest(prompt="is there a hazard?"))

    assert response.success is False
    assert response.is_mocked is True
    assert "mock" in (response.error_message or "").lower()


def test_vlm_decision_event_reports_actions_after_execution():
    engine = VLMRuleEngine(DictCfg({
        "vlm.conservative_fallback_on_failure": False,
        "vlm.retry_max_attempts": 1,
        "vlm.deduplication_cooldown_sec": 0,
    }))
    rule = VLMRule(
        rule_id="audit_actions",
        name="audit actions",
        base_class="person",
        base_min_conf=0.1,
        vlm_prompt="prompt",
        expected_keyword="yes",
        industrial_actions=[{"type": "tts", "text": "alarm"}],
    )
    mock_vlm = MagicMock()
    mock_vlm.backend = object()
    mock_vlm.analyze.return_value = "yes, confirmed"
    fd, frame_path = tempfile.mkstemp(suffix=".jpg")
    os.close(fd)
    events = []

    try:
        with patch.object(engine, "_get_vlm", return_value=mock_vlm), \
             patch.object(engine, "_execute_industrial_actions", return_value=["tts"]) as actions, \
             patch("yolov8.apps.vlm_rule_engine.event_bus.publish", side_effect=lambda topic, payload, sender=None: events.append((topic, payload))):
            engine._vlm_verify_and_act(rule, frame_path, cam_id=0)
    finally:
        os.remove(frame_path)

    assert actions.call_count == 1
    decision_payloads = [payload for _topic, payload in events if payload.get("action") == "VLM_DECISION"]
    assert decision_payloads
    assert decision_payloads[0]["params"]["actions_executed"] == ["tts"]


def test_vlm_conservative_fallback_blocks_plc_and_mqtt_by_default():
    engine = VLMRuleEngine(DictCfg({
        "vlm.conservative_fallback_on_failure": True,
        "vlm.retry_max_attempts": 1,
    }))
    rule = VLMRule(
        rule_id="fallback",
        name="fallback",
        base_class="person",
        base_min_conf=0.1,
        vlm_prompt="prompt",
        expected_keyword="yes",
        industrial_actions=[
            {"type": "modbus", "address": 1, "value": 1},
            {"type": "mqtt", "topic": "factory/alarm"},
            {"type": "tts", "text": "alarm"},
            {"type": "webhook", "url": "http://localhost/alarm"},
        ],
    )
    mock_vlm = MagicMock()
    mock_vlm.backend = object()
    mock_vlm.analyze.side_effect = RuntimeError("vlm unavailable")
    fd, frame_path = tempfile.mkstemp(suffix=".jpg")
    os.close(fd)

    try:
        with patch.object(engine, "_get_vlm", return_value=mock_vlm), \
             patch.object(engine, "_do_modbus") as modbus, \
             patch.object(engine, "_do_mqtt") as mqtt, \
             patch.object(engine, "_do_tts") as tts, \
             patch.object(engine, "_do_webhook") as webhook:
            engine._vlm_verify_and_act(rule, frame_path, cam_id=0)
    finally:
        os.remove(frame_path)

    modbus.assert_not_called()
    mqtt.assert_not_called()
    tts.assert_called_once()
    webhook.assert_called_once()


def test_system_command_diagnose_builds_health_url_from_api_config():
    cmd = SystemCommand()
    parser = argparse.ArgumentParser()
    cmd.add_arguments(parser)
    args = parser.parse_args(["--action", "diagnose"])
    mock_resp = MagicMock()
    mock_resp.status = 200
    mock_resp.__enter__.return_value = mock_resp
    seen_urls = []

    def fake_urlopen(request, timeout):
        seen_urls.append(request.full_url)
        return mock_resp

    with patch("yolov8.commands.system.get_config", return_value=DictCfg({"api.host": "192.168.0.10", "api.port": 9012})), \
         patch("urllib.request.urlopen", side_effect=fake_urlopen):
        assert cmd.execute(args) == 0

    assert seen_urls == ["http://192.168.0.10:9012/health"]


def test_api_runtime_defaults_use_one_canonical_port():
    config = DictCfg({"api.host": "0.0.0.0", "api.port": 9011})

    assert resolve_api_port(config) == 9011
    assert resolve_api_health_url(config) == "http://127.0.0.1:9011/health"
    assert resolve_watchdog_health_url(config) == resolve_api_health_url(config)
    assert ApiConfig().port == resolve_api_port({})
    assert WatchdogConfig().health_url == ""


@pytest.mark.parametrize("invalid_port", (False, True, 0, 65536, "invalid"))
def test_api_runtime_defaults_reject_invalid_ports(invalid_port):
    config = DictCfg({"api.port": invalid_port})

    assert resolve_api_port(config) == ApiConfig().port


def test_api_health_url_formats_ipv6_hosts():
    config = DictCfg({"api.host": "::1", "api.port": 9011})

    assert resolve_api_health_url(config) == "http://[::1]:9011/health"


def test_legacy_api_server_uses_canonical_api_port(monkeypatch):
    calls = []
    server = APIServer(DictCfg({"api.host": "127.0.0.1", "api.port": 9014}))
    monkeypatch.setattr(
        "yolov8.api.server.run_api_server",
        lambda **kwargs: calls.append(kwargs),
    )

    server.start(reload=False)

    assert calls == [{"host": "127.0.0.1", "port": 9014, "reload": False}]


@pytest.mark.parametrize(
    "relative_path",
    (
        "config.yaml",
        "yolov8/config.yaml",
        "yolov8/config/default_config.yaml",
    ),
)
def test_api_port_is_not_duplicated_in_gui_or_watchdog_config(relative_path):
    payload = yaml.safe_load(
        (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
    )

    assert "port" not in payload["gui"]["defaults"]["api_server"]
    assert resolve_api_port(payload) == int(payload["api"]["port"])
    assert not str(payload.get("watchdog", {}).get("health_url", "")).strip()
    assert resolve_watchdog_health_url(payload) == resolve_api_health_url(payload)


def test_system_profiler_diag_api_builds_health_url_from_api_config():
    profiler = SystemProfiler(
        config_provider=lambda: DictCfg({"api.host": "192.168.0.11", "api.port": 9013})
    )
    mock_resp = MagicMock()
    mock_resp.status = 200
    mock_resp.__enter__.return_value = mock_resp
    seen_urls = []

    def fake_urlopen(request, timeout):
        seen_urls.append(request.full_url)
        return mock_resp

    with patch("urllib.request.urlopen", side_effect=fake_urlopen), \
         patch("time.perf_counter", side_effect=[10.0, 10.01]):
        report = profiler._diag_api()

    assert report["status"] == "healthy"
    assert seen_urls == ["http://192.168.0.11:9013/health"]


def test_system_profiler_diag_io_reports_critical_before_slow():
    profiler = SystemProfiler()
    time_seq = []
    for idx in range(10):
        time_seq.append(float(idx))
        time_seq.append(float(idx) + 0.2)

    with patch("time.perf_counter", side_effect=time_seq), \
         patch("pathlib.Path.mkdir"), \
         patch("builtins.open", MagicMock()), \
         patch("os.fsync"), \
         patch("pathlib.Path.unlink"), \
         patch("pathlib.Path.rmdir"):
        report = profiler._diag_io()

    assert "critical" in report["status"]
    assert report["avg_write_latency_ms"] == 200.0


def test_watchdog_daemon_main_builds_health_url_from_api_config(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "api:\n"
        "  host: 192.168.0.12\n"
        "  port: 9014\n"
        "watchdog:\n"
        "  enabled: true\n",
        encoding="utf-8",
    )

    with patch.object(sys, "argv", ["watchdog_daemon.py", "--config", str(config_path)]), \
         patch.object(watchdog_daemon, "run_daemon") as run_daemon:
        watchdog_daemon.main()

    assert run_daemon.call_args.kwargs["health_url"] == "http://192.168.0.12:9014/health"


def test_watchdog_daemon_main_honors_disabled_config(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("watchdog:\n  enabled: false\n", encoding="utf-8")

    with patch.object(sys, "argv", ["watchdog_daemon.py", "--config", str(config_path)]), \
         patch.object(watchdog_daemon, "run_daemon") as run_daemon:
        watchdog_daemon.main()

    run_daemon.assert_not_called()


def test_watchdog_daemon_cleans_port_from_health_url():
    cleaned_ports = []

    with patch.object(watchdog_daemon, "check_api_health", return_value=False), \
         patch.object(watchdog_daemon, "clean_port_occupation", side_effect=cleaned_ports.append), \
         patch.object(watchdog_daemon, "trigger_recovery"), \
         pytest.raises(SystemExit):
        watchdog_daemon.run_daemon(
            config_path="config.yaml",
            parent_pid=None,
            check_interval=0,
            health_url="http://192.168.0.12:9014/health",
            max_failures=1,
            timeout=0.01,
            restart_cmd="",
        )

    assert cleaned_ports == [9014]


def test_system_command_reset_cam_uses_configured_camera_values():
    cmd = SystemCommand()
    parser = argparse.ArgumentParser()
    cmd.add_arguments(parser)
    args = parser.parse_args(["--action", "reset-cam"])
    config_manager = MagicMock()

    with patch("yolov8.commands.system.get_config", return_value=DictCfg({
        "vision.camera.pitch_degrees": 12.5,
        "vision.camera.height_m": 1.75,
    })), \
         patch("yolov8.utils.common.env_config.get_config_manager", return_value=config_manager):
        assert cmd.execute(args) == 0

    config_manager.set.assert_any_call("vision.camera.pitch_degrees", 12.5)
    config_manager.set.assert_any_call("vision.camera.height_m", 1.75)
