from pathlib import Path
import time
from types import SimpleNamespace

from yolov8.gui.widgets import hardware_card as hardware_card_module


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _configure_hardware_defaults(monkeypatch):
    values = {
        "hardware_card.refresh_interval_ms": 1250,
        "hardware_card.safe_threshold_pct": 40,
        "hardware_card.warning_threshold_pct": 70,
        "hardware_card.critical_threshold_pct": 90,
        "hardware_card.max_displayed_gpus": 2,
        "hardware_card.gpu_query_timeout_sec": 2,
        "hardware_card.alert_pulse_duration_ms": 800,
    }
    monkeypatch.setattr(
        hardware_card_module,
        "get_gui_int_default",
        lambda key: values[key],
        raising=False,
    )


def test_hardware_card_cuda_empty_state_is_clear(qtbot, monkeypatch):
    monkeypatch.setattr(hardware_card_module, "_TORCH_OK", False)
    _configure_hardware_defaults(monkeypatch)

    card = hardware_card_module.HardwareCard()
    qtbot.addWidget(card)
    card.stop()

    assert card._status_chip.text() == "监控中"
    assert card._gpu_count == 0
    assert card._gpu_empty_title.text() == "CUDA 未就绪"
    assert "CPU 推理" in card._gpu_empty_hint.text()


def test_hardware_card_alert_chip_tracks_pulse_state(qtbot, monkeypatch):
    monkeypatch.setattr(hardware_card_module, "_TORCH_OK", False)
    _configure_hardware_defaults(monkeypatch)

    card = hardware_card_module.HardwareCard()
    qtbot.addWidget(card)
    card.stop()

    card._start_alert_pulse()
    assert card._status_chip.text() == "高负载"
    assert card._status_chip.property("status") == "critical"
    assert not card._alert_dot.isHidden()

    card._stop_alert_pulse()
    assert card._status_chip.text() == "监控中"
    assert card._status_chip.property("status") == "monitoring"
    assert card._alert_dot.isHidden()


def test_hardware_card_uses_configured_thresholds_and_semantic_states(qtbot, monkeypatch):
    monkeypatch.setattr(hardware_card_module, "_TORCH_OK", False)
    _configure_hardware_defaults(monkeypatch)

    card = hardware_card_module.HardwareCard()
    qtbot.addWidget(card)
    card.stop()

    assert card._timer.interval() == 1250
    assert card._thresholds == (40, 70, 90)

    card._update_row(card._cpu_row, 75)
    _, name_label, bar, percent_label = card._cpu_row
    assert name_label.objectName() == "HardwareMetricName"
    assert bar.objectName() == "HardwareMetricBar"
    assert percent_label.objectName() == "HardwareMetricValue"
    assert bar.property("severity") == "warning"
    assert percent_label.property("severity") == "warning"


def test_hardware_card_exposes_watchdog_and_gateway_state(qtbot, monkeypatch):
    monkeypatch.setattr(hardware_card_module, "_TORCH_OK", False)
    _configure_hardware_defaults(monkeypatch)
    watchdog = SimpleNamespace(
        get_status=lambda: SimpleNamespace(
            gpu_temp=66.0,
            gpu_provider="nvidia_smi",
            gpu_memory_scope="device",
            state=SimpleNamespace(value="yellow"),
            last_updated=time.time(),
        ),
        is_running=lambda: True,
    )
    gateway = SimpleNamespace(
        get_memory_pressure_status=lambda: {
            "alert_active": True,
            "degraded": True,
            "cleanup_count": 1,
            "cleanup_attempt_count": 2,
            "last_sampled_at": time.time(),
        }
    )
    monkeypatch.setattr(
        hardware_card_module.HardwareWatchdog,
        "get_existing_instance",
        classmethod(lambda cls: watchdog),
    )
    monkeypatch.setattr(
        hardware_card_module.InferenceGateway,
        "get_existing_instance",
        classmethod(lambda cls: gateway),
    )

    card = hardware_card_module.HardwareCard()
    qtbot.addWidget(card)
    card.stop()
    severity, label = card._refresh_runtime_meta()

    assert severity == "warning"
    assert label == "推理降级"
    assert "66.0°C" in card._telemetry_meta.text()
    assert "nvidia_smi / 整卡" in card._telemetry_meta.text()
    assert "清理 1/2" in card._telemetry_meta.text()


def test_hardware_card_resource_critical_takes_priority_over_pressure_label(qtbot, monkeypatch):
    monkeypatch.setattr(hardware_card_module, "_TORCH_OK", False)
    _configure_hardware_defaults(monkeypatch)
    monkeypatch.setattr(
        hardware_card_module.HardwareWatchdog,
        "get_existing_instance",
        classmethod(lambda cls: None),
    )
    gateway = SimpleNamespace(
        get_memory_pressure_status=lambda: {
            "alert_active": True,
            "degraded": True,
            "cleanup_count": 0,
            "cleanup_attempt_count": 0,
            "last_sampled_at": time.time(),
        }
    )
    monkeypatch.setattr(
        hardware_card_module.InferenceGateway,
        "get_existing_instance",
        classmethod(lambda cls: gateway),
    )
    monkeypatch.setattr(hardware_card_module.psutil, "cpu_percent", lambda **kwargs: 95)
    monkeypatch.setattr(
        hardware_card_module.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(percent=20),
    )

    card = hardware_card_module.HardwareCard()
    qtbot.addWidget(card)
    card.stop()
    card._refresh()

    assert card._status_chip.text() == "高负载"
    assert card._status_chip.property("status") == "critical"


def test_hardware_card_styles_are_owned_by_both_themes():
    source = (
        PROJECT_ROOT / "yolov8" / "gui" / "widgets" / "hardware_card.py"
    ).read_text(encoding="utf-8")
    assert ".setStyleSheet(" not in source

    required_selectors = (
        "QLabel#HardwareStatusChip",
        "QFrame#HardwareGpuEmptyPanel",
        "QLabel#HardwareMetricName",
        "QProgressBar#HardwareMetricBar",
        'QProgressBar#HardwareMetricBar[severity="critical"]::chunk',
        'QLabel#HardwareMetricValue[severity="warning"]',
        'QLabel#HardwareStatusChip[status="warning"]',
        "QLabel#HardwareTelemetryMeta",
    )
    for theme_name in ("command_center.qss", "command_center_light.qss"):
        qss = (
            PROJECT_ROOT / "yolov8" / "gui" / "styles" / theme_name
        ).read_text(encoding="utf-8")
        for selector in required_selectors:
            assert selector in qss
