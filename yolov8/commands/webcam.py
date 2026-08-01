"""Local webcam inference CLI command."""

from __future__ import annotations

import argparse

from yolov8.commands.base import BaseCommand
from yolov8.commands.video_runtime import VideoInferenceRunner, VideoRunOptions
from yolov8.utils.config import get_config


class WebcamCommand(BaseCommand):
    """启动本地 USB 摄像头推理和可选实时预览。"""

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--device",
            type=int,
            default=None,
            help="摄像头设备索引，例如内置摄像头通常为 0",
        )
        parser.add_argument("--config", default="config.yaml", help="指定配置文件")
        parser.add_argument(
            "--model",
            default=None,
            help="显式指定模型产物；省略时使用全局后端策略自动选择",
        )
        parser.add_argument(
            "--hide",
            action="store_true",
            help="禁用实时预览窗口，适合无图形桌面的运行环境",
        )

    def execute(self, args: argparse.Namespace) -> int:
        config = get_config(args.config)
        device_id = (
            int(args.device)
            if args.device is not None
            else int(config.get("webcam.device"))
        )
        print(">> 启动摄像头检测")
        print(f">> 摄像头索引: {device_id}")
        print(f">> 实时显示: {not bool(args.hide)}")

        try:
            report = VideoInferenceRunner(config).run(
                VideoRunOptions(
                    source=device_id,
                    show=not bool(args.hide),
                    window_title="Webcam Live Preview",
                    model_path=getattr(args, "model", None),
                )
            )
        except Exception as exc:
            print(f"E: 摄像头处理失败: {exc}")
            return 1

        print(
            f">> 摄像头已关闭: {report.frames_read} 帧，"
            f"{report.detections} 个检测"
        )
        return 0


__all__ = ["WebcamCommand"]
