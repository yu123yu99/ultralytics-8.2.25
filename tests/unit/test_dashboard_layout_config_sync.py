from __future__ import annotations

from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATHS = (
    PROJECT_ROOT / "config.yaml",
    PROJECT_ROOT / "config.example.yaml",
    PROJECT_ROOT / "config.yaml.stable",
    PROJECT_ROOT / "yolov8" / "config.yaml",
    PROJECT_ROOT / "yolov8" / "config" / "default_config.yaml",
)
EXPECTED_DASHBOARD_CONFIG = {
    "wide_breakpoint_px": 1280,
    "compact_breakpoint_px": 720,
    "quick_actions_three_column_breakpoint_px": 1120,
    "quick_actions_two_column_breakpoint_px": 680,
    "grid_height_wide_px": 600,
    "grid_height_compact_px": 1120,
    "grid_height_single_px": 1900,
}


def test_dashboard_layout_settings_are_identical_in_all_canonical_configs():
    for path in CONFIG_PATHS:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        dashboard = document["gui"]["defaults"]["dashboard"]
        assert dashboard == EXPECTED_DASHBOARD_CONFIG, path
