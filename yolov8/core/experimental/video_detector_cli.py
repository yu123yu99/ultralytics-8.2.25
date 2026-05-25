#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
视频检测 CLI（从超大文件 video_detector.py 中抽离）
"""

from __future__ import annotations


def main() -> None:
    import argparse

    from yolov8.core.video_detector_api import run_video_detection

    parser = argparse.ArgumentParser(description="YOLOv8 视频检测器")
    parser.add_argument("--source", type=str, required=True, help="视频源（文件路径或摄像头编号0）")
    parser.add_argument("--output", type=str, help="输出视频路径")
    parser.add_argument("--conf", type=float, default=None, help="置信度阈值（0-1）")
    parser.add_argument("--iou", type=float, default=None, help="IOU阈值（0-1）")
    parser.add_argument("--imgsz", type=int, default=None, help="输入图像尺寸")
    parser.add_argument("--frame-skip", type=int, default=0, help="跳帧数（用于低性能设备）")
    parser.add_argument("--no-show", action="store_true", help="不显示结果窗口")
    parser.add_argument("--no-save", action="store_true", help="不保存结果视频")
    parser.add_argument("--model", type=str, help="模型文件路径")
    parser.add_argument("--device", type=str, default="auto", help="推理设备（auto/cpu/0/1...）")
    parser.add_argument("--screenshot-dir", type=str, default=None, help="截图保存目录（摄像头模式）")
    parser.add_argument("--dynamic-resolution", action="store_true", help="启用动态分辨率调整")

    args = parser.parse_args()

    run_video_detection(
        source=args.source,
        output=args.output,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        frame_skip=args.frame_skip,
        no_show=args.no_show,
        no_save=args.no_save,
        model_path=args.model,
        screenshot_dir=args.screenshot_dir,
        device=args.device,
        dynamic_resolution=args.dynamic_resolution,
    )


if __name__ == "__main__":
    main()
