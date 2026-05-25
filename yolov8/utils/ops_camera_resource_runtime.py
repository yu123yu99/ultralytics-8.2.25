"""Compatibility facade for camera policy, upgrade, and resource checks."""

from __future__ import annotations

from yolov8.utils.ops_camera_policy_runtime import build_camera_policy_summary
from yolov8.utils.ops_field_upgrade_assistant import run_field_upgrade_assistant
from yolov8.utils.ops_resource_guard import check_training_resource_guard

__all__ = [
    "build_camera_policy_summary",
    "run_field_upgrade_assistant",
    "check_training_resource_guard",
]
