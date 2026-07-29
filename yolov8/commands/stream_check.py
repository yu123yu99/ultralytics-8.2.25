"""Validate configured camera and RTSP stream sources."""

from __future__ import annotations

import argparse
import json

from yolov8.commands.base import BaseCommand
from yolov8.core.local_rtsp_fixture import (
    LocalRTSPFixtureConfig,
    run_local_rtsp_self_test,
)
from yolov8.core.rtsp_stream_manager import RTSPStreamManager
from yolov8.core.stream_source_validator import (
    StreamValidationResult,
    StreamValidationTarget,
    collect_configured_stream_targets,
    validate_stream_source,
    validate_stream_parameters,
)
from yolov8.utils.config import get_config


class StreamCheckCommand(BaseCommand):
    """验证摄像头、RTSP 或本地视频源是否能真实读到帧。"""

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--config", default="config.yaml", help="配置文件路径")
        parser.add_argument(
            "--source", action="append", default=[], help="额外验证的视频源，可重复传入"
        )
        parser.add_argument(
            "--timeout", type=float, default=None, help="每路源等待帧的最长秒数"
        )
        parser.add_argument(
            "--min-frames", type=int, default=None, help="判定成功所需最少帧数"
        )
        parser.add_argument("--fps", type=float, default=None, help="采集帧率上限")
        parser.add_argument(
            "--soak-sec",
            type=float,
            default=None,
            help="Minimum observation seconds before success",
        )
        parser.add_argument("--json", action="store_true", help="以 JSON 输出验证结果")
        parser.add_argument(
            "--self-test-rtsp",
            action="store_true",
            help="启动本地 RTSP 夹具并执行协议级自检",
        )
        parser.add_argument(
            "--mediamtx-bin",
            default="",
            help="MediaMTX 可执行文件路径，用于 --self-test-rtsp",
        )
        parser.add_argument(
            "--ffmpeg-bin",
            default="",
            help="ffmpeg 可执行文件路径，用于 --self-test-rtsp",
        )
        parser.add_argument(
            "--fixture-image", default="", help="RTSP 自检使用的图片夹具"
        )
        parser.add_argument(
            "--fixture-port", type=int, default=None, help="RTSP 自检监听端口"
        )
        parser.add_argument("--work-dir", default="", help="RTSP 自检临时工作目录")

    def execute(self, args: argparse.Namespace) -> int:
        config = get_config(args.config)
        targets = collect_configured_stream_targets(config)
        targets.extend(
            StreamValidationTarget(source=str(source), label=f"source:{index + 1}")
            for index, source in enumerate(args.source or [])
        )
        if not targets and not args.self_test_rtsp:
            message = (
                "未配置任何验证源。请传入 --source，或在 config.yaml 中配置 "
                "hardware_validation.camera_sources / hardware_validation.rtsp_urls。"
            )
            if args.json:
                print(
                    json.dumps(
                        {"summary": {"passed": 0, "failed": 0}, "error": message},
                        ensure_ascii=False,
                        indent=2,
                    )
                )
            else:
                print(f"[WARN] {message}")
            return 1

        try:
            timeout_sec, min_frames, fps_target, soak_sec = (
                validate_stream_parameters(
                    timeout_sec=(
                        args.timeout
                        if args.timeout is not None
                        else config.get("hardware_validation.timeout_sec", 8.0)
                    ),
                    min_frames=(
                        args.min_frames
                        if args.min_frames is not None
                        else config.get("hardware_validation.min_frames", 3)
                    ),
                    fps_target=(
                        args.fps
                        if args.fps is not None
                        else config.get("hardware_validation.fps_target", 15.0)
                    ),
                    soak_sec=(
                        args.soak_sec
                        if args.soak_sec is not None
                        else config.get("hardware_validation.soak_sec", 0.0)
                    ),
                )
            )
            fixture_port = int(
                args.fixture_port
                if args.fixture_port is not None
                else config.get("hardware_validation.rtsp_fixture_port", 18554)
            )
            if not 1 <= fixture_port <= 65535:
                raise ValueError("fixture_port must be within 1..65535")
        except (TypeError, ValueError) as exc:
            return self._emit_error(f"Invalid stream-check parameters: {exc}", args.json)

        results = [
            validate_stream_source(
                target.source,
                label=target.label,
                timeout_sec=timeout_sec,
                min_frames=min_frames,
                fps_target=fps_target,
                soak_sec=soak_sec,
                manager_factory=lambda: RTSPStreamManager(config),
            )
            for target in targets
        ]
        if args.self_test_rtsp:
            results.append(
                run_local_rtsp_self_test(
                    LocalRTSPFixtureConfig(
                        mediamtx_bin=args.mediamtx_bin
                        or config.get("hardware_validation.mediamtx_path", ""),
                        ffmpeg_bin=args.ffmpeg_bin
                        or config.get("hardware_validation.ffmpeg_path", ""),
                        source_image=args.fixture_image
                        or config.get(
                            "hardware_validation.rtsp_fixture_image",
                            "data/samples/bus.jpg",
                        ),
                        work_dir=args.work_dir
                        or config.get(
                            "hardware_validation.rtsp_fixture_work_dir",
                            "tests/pytest_tmp/local_rtsp_fixture",
                        ),
                        port=fixture_port,
                        timeout_sec=timeout_sec,
                        min_frames=min_frames,
                        fps_target=fps_target,
                        soak_sec=soak_sec,
                    )
                )
            )
        return self._emit_results(results, json_output=bool(args.json))

    @staticmethod
    def _emit_error(message: str, json_output: bool) -> int:
        if json_output:
            print(
                json.dumps(
                    {"summary": {"passed": 0, "failed": 0}, "error": message},
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            print(f"[ERROR] {message}")
        return 1

    def _emit_results(
        self, results: list[StreamValidationResult], *, json_output: bool
    ) -> int:
        failed = [result for result in results if not result.ok]
        payload = {
            "summary": {
                "passed": len(results) - len(failed),
                "failed": len(failed),
            },
            "results": [result.__dict__ for result in results],
        }
        if json_output:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            for result in results:
                status = "PASS" if result.ok else "FAIL"
                detail = (
                    f"{result.frames_seen} frame(s), {result.duration_sec:.2f}s"
                    if result.ok
                    else result.error
                )
                print(f"[{status}] {result.label or result.source}: {detail}")
            print(
                f"Summary: {payload['summary']['passed']} passed, {payload['summary']['failed']} failed"
            )
        return 1 if failed else 0


__all__ = ["StreamCheckCommand"]
