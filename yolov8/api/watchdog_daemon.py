# -*- coding: utf-8 -*-
"""
独立进程级看门狗守护进程 (WatchdogDaemon)
职责：
  - 作为独立进程运行，对推理 API 服务实施周期性的健康探测
  - 遇到多次连续故障或端口假死，强制 Kill 掉残留的旧进程
  - 自动重新拉起服务进程，交接生命周期，确保“永不停产”的超强容灾能力
"""
import argparse
import csv
import io
import logging
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from yolov8.utils.common.http_utils import build_http_request, open_http_url
from yolov8.utils.common.process_utils import (
    prepare_subprocess_command,
    resolve_executable,
)
from yolov8.utils.system.runtime_defaults import (
    resolve_watchdog_health_url,
    resolve_watchdog_timeout_sec,
)

# 设置简单的日志输出
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [Watchdog] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("WatchdogDaemon")


def _windows_system_executable(name: str) -> str:
    return resolve_executable(name, windows_system_subdir="System32")


def _validate_target_pid(pid: int) -> int:
    pid = int(pid)
    if pid <= 0:
        raise ValueError(f"PID must be positive: {pid}")
    if pid == os.getpid():
        raise ValueError("watchdog refuses to terminate its own process")
    return pid


def _parse_restart_command(restart_cmd: str) -> list[str]:
    if not restart_cmd.strip():
        project_root = Path(__file__).resolve().parents[2]
        return [str(Path(sys.executable).resolve()), str(project_root / "main.py")]

    return prepare_subprocess_command(restart_cmd)


def _windows_pid_is_running(pid: int) -> bool:
    tasklist = _windows_system_executable("tasklist")
    result = subprocess.run(  # noqa: S603 - fixed executable and validated PID
        [tasklist, "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode == 0 and any(
        len(row) > 1 and row[1].strip() == str(pid)
        for row in csv.reader(io.StringIO(result.stdout))
    )


def _endpoint_port(endpoint: str) -> Optional[int]:
    _, separator, value = endpoint.rpartition(":")
    if not separator or not value.isdigit():
        return None
    return int(value)


def _port_from_health_url(health_url: str) -> Optional[int]:
    parsed = urlparse(health_url)
    try:
        if parsed.port is not None:
            return parsed.port
    except ValueError:
        logger.warning(f"无法从健康检查地址解析端口: {health_url}")
        return None
    if parsed.scheme == "https":
        return 443
    if parsed.scheme == "http":
        return 80
    return None


def _kill_process_and_children(pid: int):
    """
    强杀指定进程及其所有子进程 (Windows 平台适配)
    """
    pid = _validate_target_pid(pid)
    logger.info(f"正在尝试强杀故障进程: PID={pid}")
    try:
        # 在 Windows 上使用 taskkill /T 递归杀子进程
        if sys.platform == "win32":
            taskkill = _windows_system_executable("taskkill")
            subprocess.run(  # noqa: S603 - fixed executable and validated PID
                [taskkill, "/F", "/T", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False
            )
        else:
            # 类 Unix 平台
            import signal
            os.kill(pid, signal.SIGKILL)
        logger.info(f"已向进程 PID={pid} 发送强杀信号")
    except Exception as e:
        logger.warning(f"强杀进程 PID={pid} 出现异常: {e}")


def check_api_health(url: str, timeout: float) -> bool:
    """
    向 API 发送 HTTP 健康检查请求 (无第三方库依赖)
    """
    try:
        req = build_http_request(url, method="GET")
        # 强设 User-Agent 规避某些防御性网关拦截
        req.add_header("User-Agent", "YOLOv8-Watchdog-Agent/1.0")
        with open_http_url(req, timeout=timeout) as response:
            if response.status == 200:
                return True
    except urllib.error.HTTPError as he:
        logger.warning(f"健康检查接口返回 HTTP 错误码: {he.code}")
    except urllib.error.URLError as ue:
        logger.warning(f"健康检查接口连接失败: {ue.reason}")
    except Exception as e:
        logger.warning(f"健康检查时发生未知异常: {e}")
    return False


def run_daemon(
    config_path: str,
    parent_pid: Optional[int],
    check_interval: float,
    health_url: str,
    max_failures: int,
    timeout: float,
    restart_cmd: str
):
    """
    看门狗守护监控主循环
    """
    logger.info(f"看门狗守护进程已独立启动 | 监听目标: {health_url}")
    logger.info(f"关联父进程 PID: {parent_pid} | 检查周期: {check_interval}秒 | 失败门限: {max_failures}次")

    if parent_pid is not None:
        parent_pid = _validate_target_pid(parent_pid)

    consecutive_failures = 0

    while True:
        # 1. 验证父进程 PID 是否存活
        if parent_pid is not None:
            try:
                # 在 Windows 上，仅通过 os.kill(pid, 0) 是不行的，可以使用 psutil 或更简单的通过 tasklist
                if sys.platform == "win32":
                    parent_alive = _windows_pid_is_running(parent_pid)
                else:
                    os.kill(parent_pid, 0)
                    parent_alive = True
            except Exception:
                parent_alive = False

            if not parent_alive:
                logger.warning(f"⚠️ 关联父进程 PID={parent_pid} 已经退出。触发自愈拉起流程...")
                trigger_recovery(config_path, parent_pid, restart_cmd)
                sys.exit(0)

        # 2. 执行网络健康度检测
        is_healthy = check_api_health(health_url, timeout)

        if is_healthy:
            if consecutive_failures > 0:
                logger.info("✓ 服务健康状态已恢复。重置失败计数。")
            consecutive_failures = 0
        else:
            consecutive_failures += 1
            logger.warning(f"❌ 服务健康检查失败! 连续失败计数: {consecutive_failures}/{max_failures}")

            # 3. 达到阈值，触发容灾重启
            if consecutive_failures >= max_failures:
                logger.error(f"🚨 服务已连续 {consecutive_failures} 次健康检查失败。启动强灾自愈流程...")
                if parent_pid is not None:
                    _kill_process_and_children(parent_pid)
                
                # 额外防范端口占用：强杀所有占用健康检查端口的残余
                cleanup_port = _port_from_health_url(health_url)
                if cleanup_port is not None:
                    clean_port_occupation(cleanup_port)
                else:
                    logger.warning(f"跳过端口清理，健康检查地址未包含可识别端口: {health_url}")
                
                # 拉起新服务并交接
                trigger_recovery(config_path, parent_pid, restart_cmd)
                sys.exit(0)

        time.sleep(check_interval)


def clean_port_occupation(port: int):
    """
    在强杀后清理可能仍然占用了 8000 端口的僵死网络线程
    """
    if sys.platform == "win32":
        try:
            netstat = _windows_system_executable("netstat")
            res = subprocess.run(  # noqa: S603 - fixed executable and arguments
                [netstat, "-ano"],
                capture_output=True,
                text=True,
                check=False
            )
            lines = res.stdout.strip().split("\n")
            pids = set()
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 4 and _endpoint_port(parts[1]) == port:
                    pid_str = parts[-1]
                    if pid_str.isdigit() and int(pid_str) > 0 and int(pid_str) != os.getpid():
                        pids.add(int(pid_str))
            
            for pid in pids:
                logger.info(f"发现残留端口占用进程 PID={pid}，正在强杀释放端口...")
                taskkill = _windows_system_executable("taskkill")
                subprocess.run(  # noqa: S603 - fixed executable and parsed PID
                    [taskkill, "/F", "/PID", str(pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False
                )
        except Exception as e:
            logger.warning(f"清理端口占用出错: {e}")


def trigger_recovery(config_path: str, parent_pid: Optional[int], restart_cmd: str):
    """
    拉起新 API 进程并交接看门狗生命周期
    """
    logger.info("🔧 正在执行自愈拉起程序...")
    
    try:
        cmd = _parse_restart_command(restart_cmd)
        logger.info(f"重新拉起服务。命令: {' '.join(cmd)}")
        # 使用 Popen 后台运行新服务，完全脱离当前看门狗的阻塞
        # 在 Windows 上使用 creationflags 防止子窗口阻塞
        creation_flags = 0
        if sys.platform == "win32":
            creation_flags = subprocess.CREATE_NEW_PROCESS_GROUP

        subprocess.Popen(  # noqa: S603 - executable resolved before launch
            cmd,
            creationflags=creation_flags,
            close_fds=True
        )
        logger.info("✓ 新服务程序已成功异步启动，看门狗已交接生命周期。")
    except Exception as e:
        logger.error(f"❌ 自动拉起服务程序失败: {e}", exc_info=True)


def main():
    parser = argparse.ArgumentParser(description="YOLOv8 边缘推理看门狗守护进程")
    parser.add_argument("--config", type=str, required=True, help="全局配置文件 yaml 路径")
    parser.add_argument("--parent-pid", type=int, default=None, help="被守护的 API 父进程 PID")
    
    # 允许命令行重写配置，供单元测试用
    parser.add_argument("--check-interval", type=float, default=None)
    parser.add_argument("--health-url", type=str, default=None)
    parser.add_argument("--max-failures", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=None)
    
    args = parser.parse_args()

    # 从 yaml 加载配置，拒绝任何代码内硬编码
    config_path = args.config
    if not os.path.exists(config_path):
        logger.error(f"配置文件路径不存在: {config_path}")
        sys.exit(1)

    try:
        import yaml
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    except Exception as e:
        logger.error(f"解析配置文件失败: {e}")
        sys.exit(1)

    # 提取参数
    wd_cfg = cfg.get("watchdog", {})
    enabled = wd_cfg.get("enabled", False)
    if not enabled:
        logger.info("看门狗已在配置中禁用，守护进程不启动。")
        return
    
    # 单元测试或参数传入重写
    check_interval = args.check_interval or float(wd_cfg.get("check_interval_sec", 10.0))
    health_url = args.health_url or resolve_watchdog_health_url(cfg)
    max_failures = args.max_failures or int(wd_cfg.get("max_failures", 3))
    timeout = args.timeout or resolve_watchdog_timeout_sec(cfg)
    restart_cmd = str(wd_cfg.get("restart_command", ""))

    # 启动看门狗主程序
    run_daemon(
        config_path=config_path,
        parent_pid=args.parent_pid,
        check_interval=check_interval,
        health_url=health_url,
        max_failures=max_failures,
        timeout=timeout,
        restart_cmd=restart_cmd
    )


if __name__ == "__main__":
    main()
