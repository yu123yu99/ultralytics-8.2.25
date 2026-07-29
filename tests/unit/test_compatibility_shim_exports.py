import importlib

import pytest


CORE_SHIMS = (
    ("notification_hub", ("NotificationHub",)),
    ("nvr_clipper", ("NVRClipper",)),
    ("radar_alarm_controller", ("RadarAlarmController",)),
    (
        "hardware_watchdog",
        (
            "HardwareWatchdog",
            "WatchdogConfig",
            "WatchdogStatus",
            "ThermalState",
            "ModelSizeHint",
        ),
    ),
    ("action_trigger", ("ActionTrigger", "ModbusAction", "MQTTAction")),
    (
        "audit_logger",
        (
            "AuditLogger",
            "AlertLogRecord",
            "DetectionStatsRecord",
            "ProtocolOpRecord",
        ),
    ),
    (
        "alert_rule_engine",
        ("AlertRuleEngine", "AlertRule", "AlertCondition", "AlertEvent"),
    ),
    (
        "twin_websocket_streamer",
        ("TwinWebSocketStreamer", "StreamerConfig", "CameraCalibration", "Projector3D"),
    ),
    ("vlm_rule_engine", ("VLMRuleEngine", "VLMRule", "VLMEvalResult")),
)


@pytest.mark.parametrize(("module_name", "expected_exports"), CORE_SHIMS)
def test_core_compatibility_shim_exports_match_relocated_module(
    module_name,
    expected_exports,
):
    shim = importlib.import_module(f"yolov8.core.{module_name}")
    target = importlib.import_module(f"yolov8.apps.{module_name}")

    assert tuple(shim.__all__) == expected_exports
    for name in expected_exports:
        assert getattr(shim, name) is getattr(target, name)


@pytest.mark.parametrize(
    ("module_name", "expected_exports"),
    (
        (
            "file",
            (
                "safe_json_load",
                "safe_json_save",
                "calculate_file_hash",
                "ensure_file_exists",
                "ensure_dir_exists",
                "validate_model_path",
                "backup_file",
                "batch_backup_files",
                "safe_copy_file",
                "atomic_write",
                "get_statistics",
                "reset_statistics",
                "validate_file_integrity",
            ),
        ),
        (
            "format_utils",
            (
                "format_timestamp",
                "format_duration",
                "format_file_size",
                "format_percentage",
                "format_fps",
                "format_number",
                "format_path",
                "format_progress",
                "format_list",
                "format_dict",
            ),
        ),
    ),
)
def test_utils_compatibility_shim_exports_match_common_module(
    module_name,
    expected_exports,
):
    shim = importlib.import_module(f"yolov8.utils.{module_name}")
    target = importlib.import_module(f"yolov8.utils.common.{module_name}")

    assert tuple(shim.__all__) == expected_exports
    for name in expected_exports:
        assert getattr(shim, name) is getattr(target, name)
