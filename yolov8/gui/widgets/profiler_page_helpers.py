#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ProfilerPage 的辅助函数。"""
from __future__ import annotations

import csv
from pathlib import Path


def create_profiler_thread(
    model_path: str,
    imgsz: int,
    repeat: int,
    device_str: str,
    parent=None,
):
    from yolov8.optimization.layer_profiler_engine import ProfilerThread

    return ProfilerThread(
        model_path=model_path,
        input_size=(1, 3, imgsz, imgsz),
        warmup=2,
        repeat=repeat,
        device_str=device_str,
        parent=parent,
    )


def export_profiler_csv(table, save_path: str) -> None:
    with open(save_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["层名称", "类型", "参数量", "延迟 (ms)", "输出形状"]
        )
        for row in range(table.rowCount()):
            writer.writerow([table.item(row, column).text() for column in range(5)])


def open_hardware_profiler_dialog(parent) -> None:
    from yolov8.gui.dialogs.hardware_profiler_dialog import HardwareProfilerDialog

    dialog = HardwareProfilerDialog(parent)
    dialog.exec()


def open_precision_align_dialog(parent) -> None:
    from yolov8.gui.dialogs.precision_align_dialog import PrecisionAlignDialog

    dialog = PrecisionAlignDialog(parent)
    dialog.exec()


__all__ = [
    "create_profiler_thread",
    "export_profiler_csv",
    "open_hardware_profiler_dialog",
    "open_precision_align_dialog",
]
