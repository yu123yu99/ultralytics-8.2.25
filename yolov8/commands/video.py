"""Video and online-stream inference CLI command."""

from __future__ import annotations

import argparse

from yolov8.commands.base import BaseCommand
from yolov8.commands.video_runtime import VideoInferenceRunner, VideoRunOptions
from yolov8.utils.config import get_config


class VideoCommand(BaseCommand):
    """启动针对本地视频或在线流媒体的逐帧推理。"""

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "source",
            help="本地视频文件、摄像头索引，或 RTSP/RTMP/HTTP/SRT 等在线流",
        )
        parser.add_argument("--config", default="config.yaml", help="指定配置文件")
        parser.add_argument(
            "--model",
            default=None,
            help="显式指定模型产物；省略时使用全局后端策略自动选择",
        )
        parser.add_argument(
            "--save",
            action="store_true",
            help="保存带检测标注的结果视频",
        )
        parser.add_argument(
            "--show",
            action="store_true",
            help="显示实时预览窗口（需要图形桌面环境）",
        )
        parser.add_argument(
            "--save-frames",
            action="store_true",
            help="保存每个存在检测目标的标注帧",
        )

    def execute(self, args: argparse.Namespace) -> int:
        config = get_config(args.config)
        print(f">> 视频源: {args.source}")
        print(f">> 实时显示: {bool(args.show)}")
        print(f">> 保存结果视频: {bool(args.save)}")
        print(f">> 保存命中帧: {bool(args.save_frames)}")

        try:
            report = VideoInferenceRunner(config).run(
                VideoRunOptions(
                    source=args.source,
                    show=bool(args.show),
                    save_video=bool(args.save),
                    save_hit_frames=bool(args.save_frames),
                    window_title="Video Inference",
                    model_path=getattr(args, "model", None),
                )
            )
        except Exception as exc:
            print(f"E: 视频处理失败: {exc}")
            return 1

        print(
            f">> 处理完成: {report.frames_read} 帧，"
            f"{report.detections} 个检测，"
            f"{report.saved_hit_frames} 张命中帧"
        )
        if report.output_path:
            print(f">> 结果视频: {report.output_path}")
        return 0


__all__ = ["VideoCommand"]
