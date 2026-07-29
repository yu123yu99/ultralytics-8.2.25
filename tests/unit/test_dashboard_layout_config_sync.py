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
    "video_card_min_width_px": 420,
    "video_card_min_height_px": 360,
    "grid_height_wide_px": 600,
    "grid_height_compact_px": 1120,
    "grid_height_single_px": 1900,
}
EXPECTED_WINDOW_CONFIG = {
    "window_width": 1280,
    "window_height": 800,
    "window_min_width": 800,
    "window_min_height": 480,
}


def test_dashboard_layout_settings_are_identical_in_all_canonical_configs():
    for path in CONFIG_PATHS:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        dashboard = document["gui"]["defaults"]["dashboard"]
        assert dashboard == EXPECTED_DASHBOARD_CONFIG, path


def test_main_window_geometry_is_identical_in_all_canonical_configs():
    for path in CONFIG_PATHS:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        gui = document["gui"]
        actual = {key: gui[key] for key in EXPECTED_WINDOW_CONFIG}
        assert actual == EXPECTED_WINDOW_CONFIG, path
