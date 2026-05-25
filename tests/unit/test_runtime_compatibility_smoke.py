#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Smoke tests for compatibility layers that unblock legacy imports."""

from __future__ import annotations

import os


def test_tensorrt_tuner_module_imports():
    import yolov8.core.tensorrt_tuner as tuner_module

    assert hasattr(tuner_module, "TensorRTTuner")


def test_common_error_handler_decorator_unblocks_legacy_modules():
    __import__("yolov8.core.tracker")
    __import__("yolov8.data.coco_converter")
    __import__("yolov8.data.splitter")


def test_legacy_compatibility_modules_are_available(tmp_path):
    from yolov8.utils import crash_recovery, health_monitor, self_healing, unified_error_handler

    assert hasattr(self_healing, "SelfHealingManager")
    assert unified_error_handler.safe_import("json", "json", None) is not None

    monitor = health_monitor.create_health_monitor(check_interval=0.1)
    status = monitor.check_health()
    assert hasattr(status, "is_healthy")
    monitor.start_monitoring()
    monitor.stop_monitoring()

    manager = crash_recovery.create_crash_recovery_manager(
        checkpoint_dir=str(tmp_path / "checkpoints"),
        training_pid_file=str(tmp_path / "train.pid"),
    )
    manager.register_training_process(os.getpid())
    info = manager.detect_crash()
    assert info.is_crashed is False
    assert info.pid == os.getpid()
