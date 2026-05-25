#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
目标跟踪模块
提供视频中目标跟踪功能，为每个检测到的目标分配唯一ID并跟踪其轨迹
"""

import os
import sys
from pathlib import Path
from typing import Optional, Any, Dict, List

# ✅ 统一初始化通用模块
from yolov8.utils.common_init import init_common_modules
from yolov8.utils.unified_error_handler import error_handler, UnifiedErrorHandler, ErrorCategory
from yolov8.utils.common.file import validate_model_path, ensure_file_exists
from yolov8.utils.yolo_family_adapter import build_capability_hint, load_yolo_family_model

# ✅ 统一初始化通用模块
config, logger, path_helper = init_common_modules()

# ✅ 新增：跟踪统计
_tracking_stats = {
    "total_tracks": 0,
    "total_videos": 0,
    "total_webcam_sessions": 0,
    "total_tracking_time": 0.0,
    "successful_tracks": 0,
    "failed_tracks": 0,
    "tracker_types_used": {},
}


@error_handler(context="YOLOv8目标跟踪", exit_on_error=True)
def track_video(
    video_path: str,
    model_path: Optional[str] = None,
    tracker_type: str = "bytetrack",
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    save: bool = True,
    show: bool = True,
    device: str = "auto",
) -> List[Any]:
    """
    对视频进行目标跟踪

    Args:
        video_path: 视频文件路径或摄像头ID（'0'表示默认摄像头）
        model_path: 模型文件路径（None则从配置读取）
        tracker_type: 跟踪器类型 ('bytetrack', 'botsort', 'ocsort')
        conf_threshold: 置信度阈值
        iou_threshold: IoU阈值
        save: 是否保存结果
        show: 是否显示结果
        device: 推理设备

    Returns:
        跟踪结果列表
    """
    logger.info("=" * 50)
    logger.info("开始目标跟踪")
    logger.info("=" * 50)

    # 获取模型路径
    if model_path is None:
        model_path = str(path_helper.get_model_path("video"))

    logger.info(f"正在加载模型: {model_path}")

    # ✅ 呆瓜式操作：模型不存在时自动下载
    try:
        validate_model_path(model_path)
    except FileNotFoundError:
        logger.info(f"模型文件不存在，尝试自动下载...")
        try:
            from yolov8.utils.model_loader import ModelLoader

            loader = ModelLoader(config)
            loader.load_for_inference(model_path)
            logger.info(f"✓ 模型已自动下载")
        except Exception as e:
            logger.error(f"自动下载模型失败: {e}")
            raise

    # 加载模型
    model, profile = load_yolo_family_model(model_path)
    if not profile.capability_enabled("track"):
        raise RuntimeError(build_capability_hint(profile, "track"))
    logger.info("模型加载完成")

    # 验证视频源
    if video_path != "0" and not Path(video_path).exists():
        raise FileNotFoundError(f"视频文件不存在: {video_path}")

    logger.info(f"视频源: {video_path}")
    logger.info(f"跟踪器类型: {tracker_type}")
    logger.info(f"参数: conf={conf_threshold}, iou={iou_threshold}")

    # ✅ 新增：记录开始时间和统计
    import time

    tracking_start = time.time()
    _tracking_stats["total_tracks"] += 1
    _tracking_stats["total_videos"] += 1
    if tracker_type not in _tracking_stats["tracker_types_used"]:
        _tracking_stats["tracker_types_used"][tracker_type] = 0
    _tracking_stats["tracker_types_used"][tracker_type] += 1

    # 执行跟踪
    logger.info("开始跟踪...")
    try:
        results = model.track(
            source=video_path,
            tracker=f"{tracker_type}.yaml",
            conf=conf_threshold,
            iou=iou_threshold,
            save=save,
            show=show,
            device=device,
            verbose=False,
        )
        _tracking_stats["successful_tracks"] += 1
    except Exception as e:
        _tracking_stats["failed_tracks"] += 1
        raise

    # ✅ 新增：更新统计
    tracking_time = time.time() - tracking_start
    _tracking_stats["total_tracking_time"] += tracking_time

    logger.info("=" * 50)
    logger.info("跟踪完成")
    logger.info("=" * 50)

    return results


@error_handler(context="YOLOv8目标跟踪", exit_on_error=True)
def track_webcam(
    camera_id: int = 0,
    model_path: Optional[str] = None,
    tracker_type: str = "bytetrack",
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    save: bool = False,
    show: bool = True,
    device: str = "auto",
) -> None:
    """
    对摄像头进行实时目标跟踪

    Args:
        camera_id: 摄像头ID
        model_path: 模型文件路径（None则从配置读取）
        tracker_type: 跟踪器类型
        conf_threshold: 置信度阈值
        iou_threshold: IoU阈值
        save: 是否保存结果视频
        show: 是否显示结果
        device: 推理设备
    """
    logger.info("=" * 50)
    logger.info("开始摄像头目标跟踪")
    logger.info("按 'q' 键退出")
    logger.info("=" * 50)

    # ✅ 新增：更新统计
    _tracking_stats["total_webcam_sessions"] += 1

    track_video(
        video_path=str(camera_id),
        model_path=model_path,
        tracker_type=tracker_type,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        save=save,
        show=show,
        device=device,
    )


def get_statistics() -> Dict[str, Any]:
    """
    获取跟踪统计信息（增强版：统一方法名称）

    Returns:
        统计字典
    """
    return get_tracking_statistics()


def get_tracking_statistics() -> Dict[str, Any]:
    """
    获取跟踪统计信息（增强版：新增功能）

    Returns:
        统计字典
    """
    stats = {
        "total_tracks": _tracking_stats["total_tracks"],
        "total_videos": _tracking_stats["total_videos"],
        "total_webcam_sessions": _tracking_stats["total_webcam_sessions"],
        "successful_tracks": _tracking_stats["successful_tracks"],
        "failed_tracks": _tracking_stats["failed_tracks"],
        "success_rate": (
            _tracking_stats["successful_tracks"] / _tracking_stats["total_tracks"]
            if _tracking_stats["total_tracks"] > 0
            else 0.0
        ),
        "total_tracking_time": _tracking_stats["total_tracking_time"],
        "average_tracking_time": (
            _tracking_stats["total_tracking_time"] / _tracking_stats["total_tracks"]
            if _tracking_stats["total_tracks"] > 0
            else 0.0
        ),
        "tracker_types_used": dict(_tracking_stats["tracker_types_used"]),
    }
    return stats


def reset_statistics():
    """
    重置跟踪统计信息（增强版：统一方法名称）
    """
    return reset_tracking_statistics()


def reset_tracking_statistics():
    """
    重置跟踪统计信息（增强版：新增功能）
    """
    global _tracking_stats
    _tracking_stats = {
        "total_tracks": 0,
        "total_videos": 0,
        "total_webcam_sessions": 0,
        "total_tracking_time": 0.0,
        "successful_tracks": 0,
        "failed_tracks": 0,
        "tracker_types_used": {},
    }


def main():
    """主函数（命令行接口）"""
    import argparse

    parser = argparse.ArgumentParser(description="YOLOv8 目标跟踪工具")
    parser.add_argument("--video", type=str, help="视频文件路径")
    parser.add_argument("--webcam", action="store_true", help="使用摄像头")
    parser.add_argument("--camera-id", type=int, default=0, help="摄像头ID（默认0）")
    parser.add_argument("--model", type=str, help="模型文件路径")
    parser.add_argument(
        "--tracker",
        type=str,
        default="bytetrack",
        choices=["bytetrack", "botsort", "ocsort"],
        help="跟踪器类型（默认bytetrack）",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("--iou", type=float, default=0.45, help="IoU阈值")
    parser.add_argument("--no-save", action="store_true", help="不保存结果")
    parser.add_argument("--no-show", action="store_true", help="不显示结果")
    parser.add_argument("--device", type=str, default="auto", help="推理设备")

    args = parser.parse_args()

    # 从配置读取默认值（如果未指定）
    if args.model is None:
        args.model = str(path_helper.get_model_path("video"))
    if args.conf is None:
        args.conf = config.get("prediction.conf", default=0.25)
    if args.iou is None:
        args.iou = config.get("prediction.iou", default=0.7)

    if args.webcam:
        track_webcam(
            camera_id=args.camera_id,
            model_path=args.model,
            tracker_type=args.tracker,
            conf_threshold=args.conf,
            iou_threshold=args.iou,
            save=not args.no_save,
            show=not args.no_show,
            device=args.device,
        )
    elif args.video:
        track_video(
            video_path=args.video,
            model_path=args.model,
            tracker_type=args.tracker,
            conf_threshold=args.conf,
            iou_threshold=args.iou,
            save=not args.no_save,
            show=not args.no_show,
            device=args.device,
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.warning("跟踪被用户中断")
        sys.exit(130)
    except Exception as e:
        UnifiedErrorHandler.handle_error(e, logger, "跟踪过程中发生错误", exit_on_error=True)
