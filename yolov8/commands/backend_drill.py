"""CLI command for a hardware-free backend degradation drill."""

from __future__ import annotations

import argparse
import json
from typing import TYPE_CHECKING, Any

from yolov8.commands.base import BaseCommand
from yolov8.simulation.backend_degradation_drill import (
    BackendDegradationDrillReport,
    run_backend_degradation_drill,
)
from yolov8.utils.config import get_config


if TYPE_CHECKING:
    from yolov8.simulation.backend_failover_soak_report import (
        BackendFailoverSoakReport,
    )
    from yolov8.simulation.real_backend_failover_drill import (
        RealBackendFailoverDrillReport,
    )
    from yolov8.simulation.rtsp_backend_failover_report import (
        RTSPBackendFailoverReport,
    )
    from yolov8.simulation.multistream_rtsp_failover_report import (
        MultiStreamRTSPFailoverReport,
    )
    from yolov8.simulation.video_backend_failover_report import (
        VideoBackendFailoverReport,
    )


def run_real_backend_failover_drill(config: Any) -> Any:
    """Import the real-model runner only when the explicit mode is requested."""

    from yolov8.simulation.real_backend_failover_drill import (
        run_real_backend_failover_drill as run_drill,
    )

    return run_drill(config)


def run_backend_failover_soak(config: Any) -> Any:
    """Import the continuous real-model runner only for explicit soak mode."""

    from yolov8.simulation.backend_failover_soak import (
        run_backend_failover_soak as run_soak,
    )

    return run_soak(config)


def run_video_backend_failover_soak(config: Any) -> Any:
    """Import the production-video runner only for its explicit mode."""

    from yolov8.simulation.video_backend_failover_soak import (
        run_video_backend_failover_soak as run_video_soak,
    )

    return run_video_soak(config)


def run_rtsp_backend_failover_soak(config: Any) -> Any:
    """Import the loopback RTSP/backend runner only for its explicit mode."""

    from yolov8.simulation.rtsp_backend_failover_soak import (
        run_rtsp_backend_failover_soak as run_rtsp_soak,
    )

    return run_rtsp_soak(config)


def run_multistream_rtsp_backend_failover_soak(config: Any) -> Any:
    """Import the multi-stream isolation runner only for its explicit mode."""

    from yolov8.simulation.multistream_rtsp_failover_soak import (
        run_multistream_rtsp_backend_failover_soak as run_multistream_soak,
    )

    return run_multistream_soak(config)


def _render_report(report: BackendDegradationDrillReport) -> None:
    print(f"本地后端降级演练: {'PASS' if report.passed else 'FAIL'}")
    print(
        "应急路径: "
        f"{report.production_candidate['backend']}"
        f"/{report.production_candidate['device']} -> "
        f"{report.emergency_candidate['backend']}"
        f"/{report.emergency_candidate['device']}"
    )
    print(
        "虚拟阈值: "
        f"告警 {report.thresholds['degraded_alert_after_sec']} 秒，"
        f"冷却 {report.thresholds['alert_cooldown_sec']} 秒，"
        "恢复失败 "
        f"{report.thresholds['recovery_failure_threshold']} 次"
    )
    print(f"本地事件/通知: {len(report.events)}/{len(report.notifications)}")
    print("检查结果:")
    for check in report.checks:
        marker = "PASS" if check.passed else "FAIL"
        print(f"- [{marker}] {check.name}: {check.detail}")
    print("安全边界: 未加载模型、未访问网络、未发送外部通知")


def _render_real_report(report: "RealBackendFailoverDrillReport") -> None:
    print(f"真实后端故障切换演练: {'PASS' if report.passed else 'FAIL'}")
    print(
        "真实切换路径: "
        f"{report.baseline.backend}/{report.baseline.device} -> "
        f"{report.degraded.backend}/{report.degraded.device} -> "
        f"{report.recovered.backend}/{report.recovered.device}"
    )
    print(
        "推理检测数: "
        f"基线 {report.baseline.detection_count}，"
        f"降级 {report.degraded.detection_count}，"
        f"恢复 {report.recovered.detection_count}"
    )
    print(
        "降级警告: "
        f"state={report.degraded.status.get('observability', {}).get('state')}，"
        "仅发布本地事件，外部通知已禁用"
    )
    print("检查结果:")
    for check in report.checks:
        marker = "PASS" if check.passed else "FAIL"
        print(f"- [{marker}] {check.name}: {check.detail}")
    print(
        "安全边界: 仅加载现有本地模型进行推理；"
        "未训练、未导出、未下载、未联网、未写入正式配置"
    )


def _render_soak_report(report: "BackendFailoverSoakReport") -> None:
    phases = {item.phase: item for item in report.phase_summaries}
    print(f"真实后端持续流量稳定性测试: {'PASS' if report.passed else 'FAIL'}")
    print(
        f"故障切换轮次: {report.rounds_completed}/{report.rounds_requested}，"
        f"推理请求: {report.request_totals['success_count']}/"
        f"{report.request_totals['request_count']} 成功"
    )
    print(
        "P95 延迟(ms): "
        f"基线 {phases['baseline'].p95_latency_ms}，"
        f"应急 {phases['degraded'].p95_latency_ms}，"
        f"恢复 {phases['recovered'].p95_latency_ms}"
    )
    print(
        "资源增长: "
        f"RSS {report.resource_trend.get('rss_growth_mb')} MiB，"
        "进程 GPU "
        f"{report.resource_trend.get('gpu_process_growth_mb')} MiB"
    )
    print("检查结果:")
    for check in report.checks:
        marker = "PASS" if check.passed else "FAIL"
        print(f"- [{marker}] {check.name}: {check.detail}")
    print(
        "安全边界: 持续流量仅使用现有本地模型推理；"
        "未训练、未导出、未下载、未联网、未写入正式配置"
    )


def _render_video_soak_report(report: "VideoBackendFailoverReport") -> None:
    print(f"真实视频后端故障切换验收: {'PASS' if report.passed else 'FAIL'}")
    print(
        f"故障切换轮次: {report.rounds_completed}/{report.rounds_requested}，"
        f"持续处理帧: {report.frame_totals['processed_frames']}"
    )
    print(
        "帧连续性: "
        f"最大时间间隔 {report.frame_totals['maximum_frame_gap_ms']} ms，"
        f"最大源帧跨度 {report.frame_totals['maximum_source_frame_gap']}"
    )
    print(
        "资源增长: "
        f"RSS {report.resource_trend.get('rss_growth_mb')} MiB，"
        f"进程 GPU {report.resource_trend.get('gpu_process_growth_mb')} MiB，"
        f"句柄 {report.resource_trend.get('handle_growth')}，"
        f"线程 {report.resource_trend.get('thread_growth')}"
    )
    print(
        "稳态增长: "
        "RSS "
        f"{report.resource_trend.get('steady_state_rss_growth_mb')} MiB，"
        "进程 GPU "
        f"{report.resource_trend.get('steady_state_gpu_process_growth_mb')} MiB，"
        f"句柄 {report.resource_trend.get('steady_state_handle_growth')}，"
        f"线程 {report.resource_trend.get('steady_state_thread_growth')}"
    )
    print("检查结果:")
    for check in report.checks:
        marker = "PASS" if check.passed else "FAIL"
        print(f"- [{marker}] {check.name}: {check.detail}")
    print(
        "安全边界: 仅使用现有本地视频和模型；"
        "未训练、未导出、未下载、未联网、未写入正式配置，"
        "外部帧联动已关闭"
    )


def _render_rtsp_soak_report(report: "RTSPBackendFailoverReport") -> None:
    print(f"本地 RTSP 断流与后端故障组合验收: {'PASS' if report.passed else 'FAIL'}")
    print(
        f"组合轮次: {report.rounds_completed}/{report.rounds_requested}，"
        f"处理帧: {report.frame_totals['processed_frames']}，"
        f"流会话: {report.frame_totals['stream_session_count']}"
    )
    for item in report.rounds:
        print(
            f"轮次 {item.round_index}: 断流识别 {item.disconnect_detection_ms} ms，"
            f"恢复拉流 {item.reconnect_elapsed_ms} ms，"
            f"后端恢复 {item.recovery_elapsed_ms} ms"
        )
    print("检查结果:")
    for check in report.checks:
        marker = "PASS" if check.passed else "FAIL"
        print(f"- [{marker}] {check.name}: {check.detail}")
    print(
        "安全边界: 仅访问 127.0.0.1 本地回环 RTSP；仅加载现有模型推理；"
        "未训练、未导出、未下载、未访问外网、未写入正式配置"
    )


def _render_multistream_rtsp_soak_report(
    report: "MultiStreamRTSPFailoverReport",
) -> None:
    print(
        "多路 RTSP 隔离性与后端故障组合验收: "
        f"{'PASS' if report.passed else 'FAIL'}"
    )
    print(
        f"流数量: {report.stream_count}，故障流: {report.target_stream_index}，"
        f"断流循环: {report.cycles_completed}/{report.cycles_requested}"
    )
    for item in report.cycles:
        print(
            f"循环 {item.cycle_index}: 断流识别 {item.disconnect_detection_ms} ms，"
            f"目标流重连 {item.reconnect_elapsed_ms} ms，"
            f"其余流结果 {item.unaffected_result_counts}"
        )
    print("检查结果:")
    for check in report.checks:
        marker = "PASS" if check.passed else "FAIL"
        print(f"- [{marker}] {check.name}: {check.detail}")
    print(
        "安全边界: 仅访问 127.0.0.1 本地回环 RTSP；仅加载现有模型推理，"
        "未训练、未导出、未下载、未访问外网、未写入正式配置"
    )


class BackendDrillCommand(BaseCommand):
    """演练后端降级与恢复；默认无模型模拟，--real 使用现有本地模型推理。"""

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--config",
            default="config.yaml",
            help="统一配置文件路径",
        )
        parser.add_argument(
            "--json",
            action="store_true",
            help="输出 JSON 演练证据",
        )
        parser.add_argument(
            "--real",
            action="store_true",
            help="执行真实模型故障切换；不训练、不导出、不下载、不联网",
        )
        parser.add_argument(
            "--soak",
            action="store_true",
            help="在 --real 模式下持续推理并重复切换，检查延迟和资源增长",
        )
        parser.add_argument(
            "--video",
            action="store_true",
            help="在 --real --soak 模式下通过生产视频线程执行切换验收",
        )
        parser.add_argument(
            "--rtsp",
            action="store_true",
            help="在 --real --soak 模式下执行本地回环 RTSP 断流与后端故障组合验收",
        )
        parser.add_argument(
            "--multi-stream",
            action="store_true",
            help="与 --rtsp 联用，执行多路 RTSP 单路故障隔离组合验收",
        )

    def execute(self, args: argparse.Namespace) -> int:
        real_mode = bool(getattr(args, "real", False))
        soak_mode = bool(getattr(args, "soak", False))
        video_mode = bool(getattr(args, "video", False))
        rtsp_mode = bool(getattr(args, "rtsp", False))
        multi_stream_mode = bool(getattr(args, "multi_stream", False))
        try:
            if soak_mode and not real_mode:
                raise ValueError("--soak requires --real")
            if video_mode and not (real_mode and soak_mode):
                raise ValueError("--video requires --real --soak")
            if rtsp_mode and not (real_mode and soak_mode):
                raise ValueError("--rtsp requires --real --soak")
            if rtsp_mode and video_mode:
                raise ValueError("--rtsp and --video are mutually exclusive")
            if multi_stream_mode and not rtsp_mode:
                raise ValueError("--multi-stream requires --rtsp")
            config = get_config(args.config)
            report = (
                run_multistream_rtsp_backend_failover_soak(config)
                if multi_stream_mode
                else run_rtsp_backend_failover_soak(config)
                if rtsp_mode
                else run_video_backend_failover_soak(config)
                if video_mode
                else run_backend_failover_soak(config)
                if soak_mode
                else run_real_backend_failover_drill(config)
                if real_mode
                else run_backend_degradation_drill(config)
            )
        except (
            OSError,
            RuntimeError,
            ValueError,
        ) as exc:
            payload = {
                "mode": "real_multistream_rtsp_backend_soak"
                if multi_stream_mode
                else "real_rtsp_backend_soak"
                if rtsp_mode
                else "real_video_soak"
                if video_mode
                else "real_soak"
                if soak_mode
                else "real"
                if real_mode
                else "simulation",
                "passed": False,
                "error": str(exc),
                "safety": {
                    "training_started": False,
                    "export_started": False,
                    "download_requested": False,
                    "network_accessed": rtsp_mode,
                    "external_network_accessed": False,
                    "external_notification_sent": False,
                },
            }
            if args.json:
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                label = (
                    "本地 RTSP 断流与后端故障组合验收"
                    if rtsp_mode
                    else "真实视频后端故障切换验收"
                    if video_mode
                    else "真实后端持续流量稳定性测试"
                    if soak_mode
                    else "真实后端故障切换演练"
                    if real_mode
                    else "本地后端降级演练"
                )
                print(f"{label}: FAIL\n原因: {exc}")
            return 1

        if args.json:
            print(json.dumps(report.as_dict(), ensure_ascii=False, indent=2))
        elif multi_stream_mode:
            _render_multistream_rtsp_soak_report(report)
        elif rtsp_mode:
            _render_rtsp_soak_report(report)
        elif video_mode:
            _render_video_soak_report(report)
        elif soak_mode:
            _render_soak_report(report)
        elif real_mode:
            _render_real_report(report)
        else:
            _render_report(report)
        return 0 if report.passed else 1


__all__ = ["BackendDrillCommand"]
