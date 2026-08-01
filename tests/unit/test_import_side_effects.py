from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _run_isolated_import(code: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT)
    env["QT_QPA_PLATFORM"] = "offscreen"
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_self_healing_import_does_not_register_alert_notifier():
    result = _run_isolated_import(
        "\n".join(
            (
                "import importlib",
                "notifier = importlib.import_module("
                "'yolov8.core.experimental.self_healing.alert_notifier')",
                "assert notifier.AlertNotifier._instance is None",
                "importlib.import_module("
                "'yolov8.core.experimental.self_healing.self_healing')",
                "assert notifier.AlertNotifier._instance is None",
                "instance = notifier.get_alert_notifier()",
                "assert instance is notifier.get_alert_notifier()",
            )
        )
    )

    assert result.returncode == 0, result.stderr


def test_compute_router_import_defers_hardware_discovery():
    result = _run_isolated_import(
        "\n".join(
            (
                "import importlib",
                "router = importlib.import_module("
                "'yolov8.core.experimental.compute_router')",
                "assert router._compute_router_instance is None",
                "instance = router.get_compute_router()",
                "assert instance is router.get_compute_router()",
            )
        )
    )

    assert result.returncode == 0, result.stderr


def test_ops_governance_runtime_supports_cold_import():
    result = _run_isolated_import(
        "from yolov8.governance import ops_governance_runtime as runtime; "
        "assert callable(runtime.generate_stability_period_report)"
    )

    assert result.returncode == 0, result.stderr
