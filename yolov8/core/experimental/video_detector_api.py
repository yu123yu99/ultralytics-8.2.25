#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
视频检测公共 API（从超大文件 video_detector.py 中抽离）

目标：
- 提供稳定、清晰的函数入口：detect_video / run_video_detection
- 兼容旧调用方：旧模块 `yolov8.core.video_detector` 仍会 re-export 这些函数
"""

from __future__ import annotations

from typing import Optional


def detect_video(
    video_path,
    model_path: Optional[str] = None,
    output_path: Optional[str] = None,
    save_result: bool = True,
    show_result: bool = True,
    show_stats: bool = True,
    conf: Optional[float] = None,
    iou: Optional[float] = None,
    imgsz: Optional[int] = None,
    use_lightweight_monitor: bool = False,
    screenshot_dir: Optional[str] = None,
    device: str = "auto",
    frame_skip: int = 0,
    dynamic_resolution: bool = False,
    min_fps: float = 15.0,
    max_fps: float = 30.0,
    min_resolution: int = 320,
    max_resolution: int = 1280,
    resolution_step: int = 64,
):
    # 延迟导入：保持启动快，也避免循环导入风险
    from yolov8.core.video_detector import detect_video as _legacy_detect_video

    return _legacy_detect_video(
        video_path=video_path,
        model_path=model_path,
        output_path=output_path,
        save_result=save_result,
        show_result=show_result,
        show_stats=show_stats,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        use_lightweight_monitor=use_lightweight_monitor,
        screenshot_dir=screenshot_dir,
        device=device,
        frame_skip=frame_skip,
        dynamic_resolution=dynamic_resolution,
        min_fps=min_fps,
        max_fps=max_fps,
        min_resolution=min_resolution,
        max_resolution=max_resolution,
        resolution_step=resolution_step,
    )


def run_video_detection(
    source,
    output: Optional[str] = None,
    conf: Optional[float] = None,
    iou: Optional[float] = None,
    imgsz: Optional[int] = None,
    frame_skip: int = 0,
    no_show: bool = False,
    no_save: bool = False,
    model_path: Optional[str] = None,
    screenshot_dir: Optional[str] = None,
    device: str = "auto",
    dynamic_resolution: bool = False,
    min_fps: float = 15.0,
    max_fps: float = 30.0,
    min_resolution: int = 320,
    max_resolution: int = 1280,
    resolution_step: int = 64,
):
    from yolov8.core.video_detector import detect_video as _legacy_detect_video
    from yolov8.utils.common_init import init_common_modules

    # 统一初始化通用模块（如果尚未初始化）
    config, _, path_helper = init_common_modules()

    # 如果没有指定模型路径，使用配置文件中的路径
    if model_path is None:
        model_path = str(path_helper.get_model_path("video"))

    return _legacy_detect_video(
        video_path=source,
        model_path=model_path,
        output_path=output,
        save_result=not no_save,
        show_result=not no_show,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        frame_skip=frame_skip,
        screenshot_dir=screenshot_dir,
        device=device if device is not None else config.get("video.device", default="auto"),
        dynamic_resolution=dynamic_resolution,
        min_fps=min_fps,
        max_fps=max_fps,
        min_resolution=min_resolution,
        max_resolution=max_resolution,
        resolution_step=resolution_step,
    )


__all__ = ["detect_video", "run_video_detection"]
