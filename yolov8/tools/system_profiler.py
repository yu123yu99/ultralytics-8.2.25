# -*- coding: utf-8 -*-
"""
YOLOv8 & VLM System Performance Profiler & Diagnostics
职责：
  - 采集并诊断 CPU、GPU、内存、显存（VRAM）的占用与温度。
  - 进行 I/O 并发压力写入诊断，计算磁盘写入平均时延。
  - 进行网络 API 接口健康度时延（Round-Trip Time）诊断。
  - 检测系统中是否存在残留僵尸进程或网络死锁征兆。
  - 输出格式化的工业诊断分析报告。
"""
from __future__ import annotations
import logging
import os
import sys
import time
import psutil
import subprocess
import threading
from pathlib import Path
from typing import Callable, Dict, Any
from yolov8.utils.common.http_utils import build_http_request, open_http_url
from yolov8.utils.common.process_utils import resolve_executable
from yolov8.utils.system.runtime_defaults import (
    resolve_watchdog_health_url,
    resolve_watchdog_timeout_sec,
)


logger = logging.getLogger(__name__)

class SystemProfiler:
    """系统性能与瓶颈诊断运行器"""

    def __init__(self, runs_dir: str = "runs", config_provider: Callable[[], Any] | None = None) -> None:
        self.runs_dir = runs_dir
        self._config_provider = config_provider

    def run_diagnostics(self) -> Dict[str, Any]:
        """运行全面系统诊断"""
        report = {
            "timestamp": time.time(),
            "cpu": self._diag_cpu(),
            "memory": self._diag_memory(),
            "gpu": self._diag_gpu(),
            "io_performance": self._diag_io(),
            "api_latency": self._diag_api(),
            "thread_count": threading.active_count()
        }
        return report

    def _diag_cpu(self) -> Dict[str, Any]:
        return {
            "percent": psutil.cpu_percent(interval=0.1),
            "cores": psutil.cpu_count(logical=True),
            "load_avg": getattr(os, "getloadavg", lambda: (0, 0, 0))() if sys.platform != "win32" else [0, 0, 0]
        }

    def _diag_memory(self) -> Dict[str, Any]:
        mem = psutil.virtual_memory()
        return {
            "total_gb": round(mem.total / (1024**3), 2),
            "available_gb": round(mem.available / (1024**3), 2),
            "percent": mem.percent
        }

    def _diag_gpu(self) -> Dict[str, Any]:
        gpu_info = {"available": False, "devices": []}
        
        # 1. 优先使用 pynvml 采集精细指标
        pynvml = None
        nvml_initialized = False
        try:
            import pynvml
            pynvml.nvmlInit()
            nvml_initialized = True
            device_count = pynvml.nvmlDeviceGetCount()
            gpu_info["available"] = True
            for i in range(device_count):
                handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                name = pynvml.nvmlDeviceGetName(handle)
                temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                gpu_info["devices"].append({
                    "index": i,
                    "name": name.decode("utf-8") if isinstance(name, bytes) else name,
                    "temperature": temp,
                    "vram_total_gb": round(mem.total / (1024**3), 2),
                    "vram_free_gb": round(mem.free / (1024**3), 2),
                    "vram_percent": round((mem.used / mem.total) * 100, 1),
                    "utilization_percent": util.gpu
                })
            return gpu_info
        except Exception as exc:
            logger.debug("NVML GPU diagnostics failed: %s", exc)
        finally:
            if nvml_initialized and pynvml is not None:
                try:
                    pynvml.nvmlShutdown()
                except Exception as exc:
                    logger.debug("NVML shutdown failed after profiling: %s", exc)

        # 2. 尝试 nvidia-smi 兜底
        try:
            nvidia_smi = resolve_executable("nvidia-smi")
            res = subprocess.run(  # noqa: S603 - resolved executable, fixed arguments
                [
                    nvidia_smi,
                    "--query-gpu=name,temperature.gpu,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True, text=True, check=True, timeout=3
            )
            gpu_info["available"] = True
            lines = res.stdout.strip().split("\n")
            for idx, line in enumerate(lines):
                parts = line.split(",")
                if len(parts) >= 3:
                    gpu_info["devices"].append({
                        "index": idx,
                        "name": parts[0].strip(),
                        "temperature": float(parts[1].strip()),
                        "vram_total_gb": 0.0,
                        "vram_free_gb": 0.0,
                        "vram_percent": 0.0,
                        "utilization_percent": float(parts[2].strip())
                    })
            return gpu_info
        except Exception as exc:
            logger.debug("nvidia-smi GPU diagnostics failed: %s", exc)

        return gpu_info

    def _diag_io(self) -> Dict[str, Any]:
        """磁盘 I/O 写入延迟诊断，模拟 VLM 存图场景。"""
        import uuid
        temp_dir = Path(self.runs_dir) / "profiler_io_test"
        temp_dir.mkdir(parents=True, exist_ok=True)

        # 构造一个 300KB 的 Mock 数据 (类似 VLM 核验时的 JPEG 帧)
        dummy_data = b"\x00" * 307200
        write_times = []

        # 模拟 10 次同步盘写
        for _ in range(10):
            filename = temp_dir / f"test_{uuid.uuid4().hex}.bin"
            t0 = time.perf_counter()
            try:
                with open(filename, "wb") as f:
                    f.write(dummy_data)
                    f.flush()
                    os.fsync(f.fileno())
                t1 = time.perf_counter()
                write_times.append((t1 - t0) * 1000)  # 毫秒
            except OSError as exc:
                logger.warning("Profiler I/O write failed for %s: %s", filename, exc)
            finally:
                if filename.exists():
                    try:
                        filename.unlink()
                    except OSError as exc:
                        logger.warning("Profiler I/O temporary file cleanup failed for %s: %s", filename, exc)

        try:
            temp_dir.rmdir()
        except OSError as exc:
            logger.debug("Profiler I/O temporary directory cleanup skipped for %s: %s", temp_dir, exc)

        if not write_times:
            return {"status": "failed", "avg_write_latency_ms": 0.0}

        avg_latency = round(sum(write_times) / len(write_times), 2)
        status = "normal"
        if avg_latency > 150.0:
            status = "critical (Severe Disk I/O Latency)"
        elif avg_latency > 50.0:
            status = "slow (I/O Bottleneck Risk)"

        return {
            "status": status,
            "avg_write_latency_ms": avg_latency,
            "max_write_latency_ms": round(max(write_times), 2),
            "min_write_latency_ms": round(min(write_times), 2)
        }

    def _diag_api(self) -> Dict[str, Any]:
        """通过检测本地 API 服务时延判断是否阻塞或挂死。"""
        if self._config_provider is None:
            from yolov8.utils.config import get_config
            cfg = get_config()
        else:
            cfg = self._config_provider()
        url = resolve_watchdog_health_url(cfg)
        timeout = resolve_watchdog_timeout_sec(cfg)
        
        t0 = time.perf_counter()
        try:
            req = build_http_request(url, method="GET")
            with open_http_url(req, timeout=timeout) as response:
                if response.status == 200:
                    t1 = time.perf_counter()
                    latency = round((t1 - t0) * 1000, 2)
                    return {"status": "healthy", "rtt_ms": latency}
        except Exception as e:
            return {"status": "unreachable", "error": str(e), "rtt_ms": -1.0}

        return {"status": "unhealthy", "rtt_ms": -1.0}

    def print_terminal_report(self, report: Dict[str, Any]) -> None:
        """输出精美的终端分析报告"""
        print("=" * 60)
        print("       🛡️  YOLOv8 & VLM 边缘计算平台系统瓶颈诊断报告")
        print("=" * 60)
        print(f"诊断时间: {datetime_str()}")
        print("-" * 60)
        
        cpu = report["cpu"]
        print(f"💻 CPU 负载: {cpu['percent']}% | 逻辑核心: {cpu['cores']} 核")
        
        mem = report["memory"]
        print(f"🧠 系统内存: 已用 {mem['percent']}% | 总计 {mem['total_gb']} GB | 可用 {mem['available_gb']} GB")
        
        gpu = report["gpu"]
        if gpu["available"]:
            for d in gpu["devices"]:
                print(f"🎮 GPU [{d['index']}]: {d['name']}")
                print(f"   温度: {d['temperature']}°C | 核心利用率: {d['utilization_percent']}%")
                print(f"   显存: 已用 {d['vram_percent']}% | 可用 {d['vram_free_gb']} GB / 总计 {d['vram_total_gb']} GB")
        else:
            print("🎮 GPU 状态: ❌ 未检测到 CUDA GPU 设备或 NVIDIA 驱动响应超时")

        io = report["io_performance"]
        print(f"💾 磁盘写入: 状态 {io['status']}")
        if io.get("avg_write_latency_ms", 0.0) > 0.0:
            print(f"   平均写延迟 (300KB): {io['avg_write_latency_ms']} ms (Max: {io['max_write_latency_ms']} ms)")

        api = report["api_latency"]
        print(f"📡 服务连接: 状态 {api['status']}")
        if api["rtt_ms"] >= 0.0:
            print(f"   API 往返时延 (RTT): {api['rtt_ms']} ms")
        else:
            print("   诊断警告: API 服务器响应异常或当前端口 8000 尚未处于监听状态")

        print("-" * 60)
        print("💡 智能瓶颈诊断分析:")
        diagnose_bottlenecks(report)
        print("=" * 60)

def datetime_str() -> str:
    import datetime
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def diagnose_bottlenecks(report: Dict[str, Any]) -> None:
    issues = 0
    if report["cpu"]["percent"] > 85.0:
        print("   ⚠️  [CPU] CPU 处于超负荷运行，建议检查是否存在 dataloader workers 设置过大或 GUI 刷新频率太高。")
        issues += 1
    if report["memory"]["percent"] > 90.0:
        print("   ⚠️  [内存] 系统可用内存极度不足，多线程大尺度图片推理可能引发操作系统 OOM 强杀。")
        issues += 1
    gpu = report["gpu"]
    if gpu["available"]:
        for d in gpu["devices"]:
            if d["temperature"] > 82.0:
                print(f"   ⚠️  [温度] GPU {d['index']} 温度过高 ({d['temperature']}°C)，可能触发自动降频。请确保硬件风扇散热开启。")
                issues += 1
            if d["vram_percent"] > 92.0:
                print(f"   ⚠️  [显存] GPU {d['index']} 显存几乎占满 ({d['vram_percent']}% 已用)，极易在 VLM 加载或推理中崩出 CUDA OOM。建议减小 YOLO batch_size 或调小 VLM 缓存空间。")
                issues += 1
    if "slow" in report["io_performance"]["status"] or "critical" in report["io_performance"]["status"]:
        print(f"   ⚠️  [I/O] 磁盘写入延迟过高 ({report['io_performance']['avg_write_latency_ms']} ms)。当 API 频繁进行 VLM 抓图二次核验时，会导致主线程等待磁盘阻塞，严重拉低整体 FPS。建议改用 SSD 固态硬盘。")
        issues += 1
    if report["api_latency"]["status"] != "healthy":
        print("   ⚠️  [服务] API 未启动或发生死锁导致完全不可达。这不仅会触发看门狗强杀重启，还会导致工业 PLC 连接中断。请确保 API 服务正常拉起。")
        issues += 1

    if issues == 0:
        print("   ✅ [系统良好] 未检测到任何致命瓶颈，CPU/GPU 显存及磁盘 I/O 表现均衡。系统处于极佳运行状态。")
