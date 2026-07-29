# -*- coding: utf-8 -*-
"""System level tools command (watchdog, calibration, VLM diagnosis)."""

from __future__ import annotations
import argparse
from yolov8.commands.base import BaseCommand
from yolov8.utils.common.http_utils import build_http_request, open_http_url
from yolov8.utils.config import get_config
from yolov8.utils.system.runtime_defaults import (
    resolve_camera_reset_defaults,
    resolve_watchdog_health_url,
    resolve_watchdog_timeout_sec,
)

class SystemCommand(BaseCommand):
    """边缘自愈守护与自校准系统运维工具"""

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--config", default="config.yaml", help="配置文件路径")
        parser.add_argument(
            "--action",
            required=True,
            choices=["watchdog", "diagnose", "reset-cam", "profile"],
            help="要执行的运维动作: watchdog (启动独立看门狗服务), diagnose (测试接口健康), reset-cam (重置相机外参到默认值), profile (评估计算平台系统瓶颈)",
        )

    def execute(self, args: argparse.Namespace) -> int:
        cfg = get_config(args.config)
        action = args.action

        if action == "profile":
            from yolov8.tools.system_profiler import SystemProfiler
            print("⚡ 开始进行 YOLOv8 & VLM 系统性能与瓶颈诊断评估...")
            profiler = SystemProfiler()
            report = profiler.run_diagnostics()
            profiler.print_terminal_report(report)
            return 0

        elif action == "watchdog":
            import sys
            import os
            import subprocess
            
            # 找到 watchdog_daemon.py
            api_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "api")
            watchdog_script = os.path.join(api_dir, "watchdog_daemon.py")
            if not os.path.exists(watchdog_script):
                print(f"❌ 找不到看门狗守护脚本: {watchdog_script}")
                return 1

            cmd = [
                sys.executable,
                watchdog_script,
                "--config", os.path.abspath(args.config)
            ]
            print(f"⚡ 正在拉起独立看门狗守护进程: {' '.join(cmd)}")
            try:
                subprocess.run(cmd, check=True)  # noqa: S603 - sys.executable, fixed script
                return 0
            except KeyboardInterrupt:
                print("\n⏹ 用户手动中断看门狗守护")
                return 0
            except Exception as e:
                print(f"❌ 看门狗运行失败: {e}")
                return 1

        elif action == "diagnose":
            import urllib.request
            import urllib.error
            url = resolve_watchdog_health_url(cfg)
            timeout = resolve_watchdog_timeout_sec(cfg)
            
            print(f"⚡ 正在测试 API 接口健康状况: URL={url} | 超时={timeout}秒")
            try:
                req = build_http_request(url, method="GET")
                req.add_header("User-Agent", "YOLOv8-CLI-Diag/1.0")
                with open_http_url(req, timeout=timeout) as response:
                    print(f"✓ 接口响应正常。HTTP Code: {response.status}")
                    return 0
            except urllib.error.HTTPError as he:
                print(f"❌ 接口访问失败。HTTP 错误码: {he.code}")
                return 1
            except urllib.error.URLError as ue:
                print(f"❌ 接口连接失败。原因: {ue.reason}")
                return 1
            except Exception as e:
                print(f"❌ 诊断中捕获未知异常: {e}")
                return 1

        elif action == "reset-cam":
            try:
                from yolov8.utils.common.env_config import get_config_manager
                cm = get_config_manager()
                pitch_degrees, height_m = resolve_camera_reset_defaults(cfg)
                cm.set("vision.camera.pitch_degrees", pitch_degrees)
                cm.set("vision.camera.height_m", height_m)
                cm.save()
                print(f"✓ 成功重置相机初始外参 (Pitch={pitch_degrees}°, Height={height_m}m)")
                return 0
            except Exception as e:
                print(f"❌ 重置外参失败: {e}")
                return 1

        return 0
