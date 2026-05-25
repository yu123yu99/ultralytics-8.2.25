"""
Compatibility shim for tests and legacy imports.

Tests patch `yolov8_auto_workflow.run_command`, while the actual implementation
exists in `yolov8.core.workflow`.
"""

from yolov8.core.workflow import run_command  # noqa: F401
