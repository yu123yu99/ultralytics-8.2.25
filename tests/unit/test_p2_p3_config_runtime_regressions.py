import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import yaml

from yolov8.apps.alert_rule_engine import AlertCondition, AlertRule, AlertRuleEngine
from yolov8.apps.audit_logger import AuditLogger
from yolov8.utils.vision.vision_blackbox import VisionBlackbox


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


def test_vision_blackbox_vlm_report_uses_configured_backend(tmp_path):
    cfg = DictCfg(
        {
            "blackbox.output_dir": str(tmp_path),
            "blackbox.vlm_report.enabled": True,
            "blackbox.vlm_report.backend": "gemini",
            "blackbox.vlm_report.timeout_sec": 1.75,
        }
    )
    blackbox = VisionBlackbox(cfg=cfg)
    _, encoded = cv2.imencode(".jpg", np.zeros((16, 16, 3), dtype=np.uint8))
    seen_configs = []

    class FakeReasoner:
        def reason_scene(self, frame):
            assert frame.shape[:2] == (16, 16)
            return "configured report"

    def fake_create_vlm_reasoner(config):
        seen_configs.append(config)
        return FakeReasoner()

    with patch("yolov8.utils.ai.vlm_reasoning.create_vlm_reasoner", side_effect=fake_create_vlm_reasoner):
        blackbox._async_save_worker([encoded.tobytes()], "unit")

    assert seen_configs == [{"backend": "gemini", "timeout_sec": 1.75}]
    assert list(tmp_path.glob("blackbox_unit_*.mp4.report.txt"))


def test_alert_rule_engine_webhook_uses_configured_timeout(monkeypatch):
    cfg = DictCfg({"alert.webhook_timeout_sec": 7.5})
    engine = AlertRuleEngine(cfg=cfg)
    rule = AlertRule(
        id="webhook_timeout",
        name="webhook timeout",
        enabled=True,
        condition=AlertCondition(),
        actions=["webhook"],
        webhook_url="http://example.invalid/hook",
    )
    seen_timeouts = []

    class InlineThread:
        def __init__(self, target, *args, **kwargs):
            self.target = target

        def start(self):
            self.target()

    def fake_urlopen(request, timeout):
        seen_timeouts.append(timeout)
        raise RuntimeError("stop before network")

    monkeypatch.setattr("threading.Thread", InlineThread)
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    engine._do_webhook(rule)

    assert seen_timeouts == [7.5]


def test_alert_rule_engine_serial_uses_configured_port_baud_and_timeout(monkeypatch):
    cfg = DictCfg(
        {
            "alert.serial_port": "COM9",
            "alert.serial_baud": 115200,
            "alert.serial_timeout_sec": 2.25,
        }
    )
    engine = AlertRuleEngine(cfg=cfg)
    serial_calls = []

    class FakeSerial:
        is_open = True

        def __init__(self, port, baud, timeout):
            serial_calls.append((port, baud, timeout))

        def write(self, payload):
            serial_calls.append(("write", payload))

    serial_module = ModuleType("serial")
    serial_module.Serial = FakeSerial
    monkeypatch.setitem(sys.modules, "serial", serial_module)

    engine._do_serial("FF 01")

    assert serial_calls[0] == ("COM9", 115200, 2.25)
    assert serial_calls[1] == ("write", bytes.fromhex("FF01"))


def test_audit_logger_uses_configured_runtime_parameters(tmp_path, monkeypatch):
    cfg = DictCfg(
        {
            "audit.sqlite_timeout_sec": 8.0,
            "audit.queue_get_timeout_sec": 0.12,
            "audit.batch_size": 7,
            "audit.flush_interval_sec": 0.34,
            "audit.writer_join_timeout_sec": 1.2,
            "audit.queue_maxsize": 123,
            "audit.alert_enqueue_timeout_sec": 0.2,
            "audit.clip_error_max_chars": 321,
        }
    )

    class FakeConnection:
        row_factory = None

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def executescript(self, script):
            return None

        def execute(self, *args, **kwargs):
            return MagicMock(fetchone=lambda: None, fetchall=lambda: [])

        def commit(self):
            return None

        def close(self):
            return None

    connect_calls = []

    def fake_connect(path, *args, **kwargs):
        connect_calls.append({"path": path, **kwargs})
        return FakeConnection()

    class FakeThread:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

        def start(self):
            return None

        def join(self, timeout=None):
            connect_calls.append({"join_timeout": timeout})

    monkeypatch.setattr("sqlite3.connect", fake_connect)
    monkeypatch.setattr("threading.Thread", FakeThread)

    logger = AuditLogger(db_path=str(tmp_path / "audit.db"), cfg=cfg)
    logger._get_read_conn()
    logger.close()

    assert logger._sqlite_timeout_sec == 8.0
    assert logger._queue_get_timeout_sec == 0.12
    assert logger._batch_size == 7
    assert logger._flush_interval_sec == 0.34
    assert logger._queue.maxsize == 123
    assert logger._alert_enqueue_timeout_sec == 0.2
    assert logger._clip_error_max_chars == 321
    assert connect_calls[0]["timeout"] == 8.0
    assert connect_calls[1]["timeout"] == 8.0
    assert connect_calls[-1]["join_timeout"] == 1.2


def test_runtime_defaults_are_declared_in_unified_config_files():
    for config_path in (
        PROJECT_ROOT / "config.yaml",
        PROJECT_ROOT / "yolov8" / "config.yaml",
        PROJECT_ROOT / "yolov8" / "config" / "default_config.yaml",
    ):
        data = yaml.safe_load(config_path.read_text(encoding="utf-8"))

        assert data["alert"]["serial_port"] == ""
        assert data["alert"]["serial_baud"] == 9600
        assert data["alert"]["serial_timeout_sec"] == 1.0
        assert data["alert"]["webhook_timeout_sec"] == 3.0

        assert data["audit"]["sqlite_timeout_sec"] == 5.0
        assert data["audit"]["queue_get_timeout_sec"] == 0.5
        assert data["audit"]["batch_size"] == 50
        assert data["audit"]["flush_interval_sec"] == 0.5
        assert data["audit"]["writer_join_timeout_sec"] == 5.0
        assert data["audit"]["queue_maxsize"] == 10000
        assert data["audit"]["alert_enqueue_timeout_sec"] == 0.25
        assert data["audit"]["clip_error_max_chars"] == 1000

        assert data["blackbox"]["vlm_report"]["enabled"] is True
        assert data["blackbox"]["vlm_report"]["backend"] == "mock"
        assert data["blackbox"]["vlm_report"]["timeout_sec"] == 5.0
