"""
资源管理系统
提供GPU内存管理、文件句柄管理、资源监控和自动清理功能
"""

import gc
import os
import sys
import time
import threading
import psutil
from contextlib import contextmanager
from typing import Optional, Dict, Any, List, Callable, Union
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None

from yolov8.utils.common.standardized_logger import get_logger

# ✅ 统一错误处理导入
try:
    from yolov8.utils.common.error_management import handle_file_errors, handle_model_errors
except ImportError:

    def handle_file_errors(func):
        return func

    def handle_model_errors(func):
        return func


logger = get_logger(__name__)


def _running_under_pytest() -> bool:
    """Return True when the current interpreter is executing pytest."""
    if "pytest" in sys.modules:
        return True
    if os.getenv("PYTEST_CURRENT_TEST") is not None:
        return True
    executable = Path(sys.argv[0]).name.lower() if sys.argv else ""
    return "pytest" in executable


def _should_skip_shutdown_log() -> bool:
    """Best-effort guard for late shutdown logging during interpreter teardown."""
    if _running_under_pytest():
        return True

    is_finalizing = getattr(sys, "is_finalizing", None)
    if callable(is_finalizing) and is_finalizing():
        return True

    if threading.current_thread() is not threading.main_thread():
        return True

    raw_logger = getattr(logger, "logger", None)
    if raw_logger is None:
        return False

    saw_stream_handler = False
    for handler in getattr(raw_logger, "handlers", []):
        stream = getattr(handler, "stream", None)
        if stream is None:
            continue
        saw_stream_handler = True
        if not getattr(stream, "closed", False):
            return False

    return saw_stream_handler


def _safe_shutdown_log(level: str, message: str) -> None:
    """解释器收尾阶段避免向已关闭流继续写日志。"""
    if _should_skip_shutdown_log():
        return
    try:
        getattr(logger, level)(message)
    except ValueError:
        return
    except Exception:
        return


@dataclass
class ResourceStats:
    """资源统计信息"""

    timestamp: datetime = field(default_factory=datetime.now)
    cpu_percent: float = 0.0
    memory_percent: float = 0.0
    memory_used: int = 0
    memory_available: int = 0
    disk_usage: Dict[str, Any] = field(default_factory=dict)
    gpu_stats: List[Dict[str, Any]] = field(default_factory=list)
    open_files: int = 0
    thread_count: int = 0


@dataclass
class ResourceThresholds:
    """资源阈值配置"""

    cpu_warning: float = 80.0
    cpu_critical: float = 95.0
    memory_warning: float = 85.0
    memory_critical: float = 95.0
    gpu_memory_warning: float = 90.0
    gpu_memory_critical: float = 98.0
    disk_warning: float = 85.0
    disk_critical: float = 95.0
    open_files_warning: int = 1000
    open_files_critical: int = 2000


class ResourceMonitor:
    """资源监控器"""

    def __init__(self, thresholds: Optional[ResourceThresholds] = None):
        self.thresholds = thresholds or ResourceThresholds()
        self.monitoring = False
        self.monitor_thread: Optional[threading.Thread] = None
        self.stats_history: List[ResourceStats] = []
        self.max_history_size = 1000
        self.alert_callbacks: List[Callable[[str, ResourceStats], None]] = []
        self._lock = threading.Lock()

    def add_alert_callback(self, callback: Callable[[str, ResourceStats], None]):
        """添加告警回调"""
        self.alert_callbacks.append(callback)

    def start_monitoring(self, interval: int = 30):
        """开始资源监控"""
        if self.monitoring:
            logger.warning("Resource monitoring is already running")
            return

        self.monitoring = True
        self.monitor_thread = threading.Thread(
            target=self._monitor_loop, args=(interval,), daemon=True, name="ResourceMonitor"
        )
        self.monitor_thread.start()
        logger.info(f"Resource monitoring started with {interval}s interval")

    def stop_monitoring(self):
        """停止资源监控"""
        if not self.monitoring:
            return

        self.monitoring = False
        if self.monitor_thread and self.monitor_thread.is_alive():
            self.monitor_thread.join(timeout=5)

        logger.info("Resource monitoring stopped")

    def _monitor_loop(self, interval: int):
        """监控循环"""
        while self.monitoring:
            try:
                stats = self.get_current_stats()

                with self._lock:
                    self.stats_history.append(stats)
                    if len(self.stats_history) > self.max_history_size:
                        self.stats_history.pop(0)

                # 检查阈值并发送告警
                self._check_thresholds(stats)

                for _ in range(max(1, int(interval * 10))):
                    if not self.monitoring:
                        return
                    time.sleep(interval / max(1, int(interval * 10)))

            except Exception as e:
                logger.error(f"Resource monitoring error: {e}")
                for _ in range(max(1, int(interval * 10))):
                    if not self.monitoring:
                        return
                    time.sleep(interval / max(1, int(interval * 10)))

    @handle_file_errors
    def get_current_stats(self) -> ResourceStats:
        """获取当前资源统计"""
        stats = ResourceStats()

        try:
            # CPU和内存统计
            stats.cpu_percent = psutil.cpu_percent(interval=1)
            memory = psutil.virtual_memory()
            stats.memory_percent = memory.percent
            stats.memory_used = memory.used
            stats.memory_available = memory.available

            # 磁盘使用统计
            try:
                disk = psutil.disk_usage("/")
                stats.disk_usage = {
                    "total": disk.total,
                    "used": disk.used,
                    "free": disk.free,
                    "percent": (disk.used / disk.total) * 100,
                }
            except Exception as e:
                logger.debug(f"Failed to get disk usage: {e}")

            # 进程统计
            try:
                process = psutil.Process()
                stats.open_files = len(process.open_files())
                stats.thread_count = process.num_threads()
            except Exception as e:
                logger.debug(f"Failed to get process stats: {e}")

            # GPU统计
            if TORCH_AVAILABLE and torch.cuda.is_available():
                stats.gpu_stats = self._get_gpu_stats()

        except Exception as e:
            logger.error(f"Failed to collect resource stats: {str(e)}", exc_info=True)

        return stats

    @handle_model_errors
    def _get_gpu_stats(self) -> List[Dict[str, Any]]:
        """获取GPU统计信息"""
        gpu_stats = []

        try:
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                memory_allocated = torch.cuda.memory_allocated(i)
                memory_reserved = torch.cuda.memory_reserved(i)
                memory_total = props.total_memory

                gpu_info = {
                    "device_id": i,
                    "name": props.name,
                    "memory_allocated": memory_allocated,
                    "memory_reserved": memory_reserved,
                    "memory_total": memory_total,
                    "memory_percent": (memory_allocated / memory_total) * 100,
                    "compute_capability": f"{props.major}.{props.minor}",
                }
                gpu_stats.append(gpu_info)

        except Exception as e:
            logger.error(f"Failed to get GPU stats: {str(e)}", exc_info=True)

        return gpu_stats

    def _check_thresholds(self, stats: ResourceStats):
        """检查资源阈值"""
        alerts = []

        # CPU检查
        if stats.cpu_percent >= self.thresholds.cpu_critical:
            alerts.append(f"CRITICAL: CPU usage {stats.cpu_percent:.1f}%")
        elif stats.cpu_percent >= self.thresholds.cpu_warning:
            alerts.append(f"WARNING: CPU usage {stats.cpu_percent:.1f}%")

        # 内存检查
        if stats.memory_percent >= self.thresholds.memory_critical:
            alerts.append(f"CRITICAL: Memory usage {stats.memory_percent:.1f}%")
        elif stats.memory_percent >= self.thresholds.memory_warning:
            alerts.append(f"WARNING: Memory usage {stats.memory_percent:.1f}%")

        # 磁盘检查
        if stats.disk_usage:
            disk_percent = stats.disk_usage.get("percent", 0)
            if disk_percent >= self.thresholds.disk_critical:
                alerts.append(f"CRITICAL: Disk usage {disk_percent:.1f}%")
            elif disk_percent >= self.thresholds.disk_warning:
                alerts.append(f"WARNING: Disk usage {disk_percent:.1f}%")

        # GPU内存检查
        for gpu in stats.gpu_stats:
            gpu_memory_percent = gpu.get("memory_percent", 0)
            if gpu_memory_percent >= self.thresholds.gpu_memory_critical:
                alerts.append(f"CRITICAL: GPU {gpu['device_id']} memory {gpu_memory_percent:.1f}%")
            elif gpu_memory_percent >= self.thresholds.gpu_memory_warning:
                alerts.append(f"WARNING: GPU {gpu['device_id']} memory {gpu_memory_percent:.1f}%")

        # 文件句柄检查
        if stats.open_files >= self.thresholds.open_files_critical:
            alerts.append(f"CRITICAL: Open files {stats.open_files}")
        elif stats.open_files >= self.thresholds.open_files_warning:
            alerts.append(f"WARNING: Open files {stats.open_files}")

        # 发送告警
        for alert in alerts:
            logger.warning(alert)
            for callback in self.alert_callbacks:
                try:
                    callback(alert, stats)
                except Exception as e:
                    logger.error(f"Alert callback failed: {e}")

    def get_stats_history(self, duration: Optional[timedelta] = None) -> List[ResourceStats]:
        """获取历史统计数据"""
        with self._lock:
            if duration is None:
                return self.stats_history.copy()

            cutoff_time = datetime.now() - duration
            return [stats for stats in self.stats_history if stats.timestamp >= cutoff_time]


class FileManager:
    """文件管理器"""

    def __init__(self):
        self.open_files: Dict[str, Any] = {}
        self._file_handles: Dict[str, List[Any]] = {}
        self._lock = threading.Lock()

    @handle_file_errors
    @contextmanager
    def open_file(self, file_path: Union[str, Path], mode: str = "r", encoding: Optional[str] = None, **kwargs):
        """安全的文件打开上下文管理器"""
        file_path = str(file_path)
        file_handle = None

        try:
            open_kwargs = dict(kwargs)
            if encoding is not None:
                open_kwargs["encoding"] = encoding
            with open(file_path, mode, **open_kwargs) as file_handle:
                with self._lock:
                    handles = self._file_handles.setdefault(file_path, [])
                    handles.append(file_handle)
                    self.open_files[file_path] = {
                        "mode": mode,
                        "opened_at": datetime.now(),
                        "thread_id": threading.get_ident(),
                        "open_count": len(handles),
                    }

                logger.debug(f"Opened file: {file_path} (mode: {mode})")
                yield file_handle
                logger.debug(f"Closed file: {file_path}")

        except Exception as e:
            logger.error(f"File operation failed for {file_path}: {e}")
            raise
        finally:
            with self._lock:
                handles = self._file_handles.get(file_path, [])
                if file_handle in handles:
                    handles.remove(file_handle)
                if handles:
                    self.open_files[file_path]["open_count"] = len(handles)
                else:
                    self._file_handles.pop(file_path, None)
                    self.open_files.pop(file_path, None)

    def get_open_files(self) -> Dict[str, Any]:
        """获取当前打开的文件列表"""
        with self._lock:
            return self.open_files.copy()

    def force_close_all(self):
        """强制关闭所有打开的文件（紧急情况使用）"""
        _safe_shutdown_log("warning", "Force closing all open files")
        with self._lock:
            handles = [
                handle
                for path_handles in self._file_handles.values()
                for handle in path_handles
            ]
            self._file_handles.clear()
            self.open_files.clear()
        for handle in handles:
            if not handle.closed:
                try:
                    handle.close()
                except Exception as exc:
                    logger.error(f"Failed to force-close file: {exc}")


class GPUMemoryManager:
    """GPU内存管理器"""

    def __init__(self):
        self.memory_snapshots: List[Dict[str, Any]] = []
        self.leak_threshold = 100 * 1024 * 1024  # 100MB

    @contextmanager
    def gpu_memory_context(self, device: Optional[Union[str, int]] = None, clear_cache: bool = True):
        """GPU内存上下文管理器"""
        if not TORCH_AVAILABLE or not torch.cuda.is_available():
            yield
            return

        # 确定设备
        if device is None:
            device = torch.cuda.current_device()
        elif isinstance(device, str):
            device = int(device) if device.isdigit() else torch.cuda.current_device()

        # 记录初始内存状态
        initial_allocated = torch.cuda.memory_allocated(device)
        initial_reserved = torch.cuda.memory_reserved(device)

        logger.debug(
            f"GPU {device} initial memory - Allocated: {initial_allocated / 1024**2:.1f}MB, "
            f"Reserved: {initial_reserved / 1024**2:.1f}MB"
        )

        try:
            yield device
        finally:
            # 清理GPU内存
            if clear_cache:
                torch.cuda.empty_cache()

            # 检查内存泄漏
            final_allocated = torch.cuda.memory_allocated(device)
            final_reserved = torch.cuda.memory_reserved(device)

            allocated_diff = final_allocated - initial_allocated
            reserved_diff = final_reserved - initial_reserved

            logger.debug(
                f"GPU {device} final memory - Allocated: {final_allocated / 1024**2:.1f}MB, "
                f"Reserved: {final_reserved / 1024**2:.1f}MB"
            )

            if allocated_diff > self.leak_threshold:
                logger.warning(
                    f"Potential GPU memory leak detected on device {device}: "
                    f"{allocated_diff / 1024**2:.1f}MB not released"
                )

            # 记录内存快照
            self.memory_snapshots.append(
                {
                    "timestamp": datetime.now(),
                    "device": device,
                    "initial_allocated": initial_allocated,
                    "final_allocated": final_allocated,
                    "allocated_diff": allocated_diff,
                    "initial_reserved": initial_reserved,
                    "final_reserved": final_reserved,
                    "reserved_diff": reserved_diff,
                }
            )

            # 限制快照历史大小
            if len(self.memory_snapshots) > 100:
                self.memory_snapshots.pop(0)

    @handle_model_errors
    def get_memory_info(self, device: Optional[int] = None) -> Dict[str, Any]:
        """获取GPU内存信息"""
        if not TORCH_AVAILABLE or not torch.cuda.is_available():
            return {}

        if device is None:
            device = torch.cuda.current_device()

        try:
            props = torch.cuda.get_device_properties(device)
            allocated = torch.cuda.memory_allocated(device)
            reserved = torch.cuda.memory_reserved(device)
            total = props.total_memory

            return {
                "device": device,
                "name": props.name,
                "total_memory": total,
                "allocated_memory": allocated,
                "reserved_memory": reserved,
                "free_memory": total - reserved,
                "utilization_percent": (allocated / total) * 100,
                "compute_capability": f"{props.major}.{props.minor}",
            }
        except Exception as e:
            logger.error(f"Failed to get GPU memory info: {e}")
            return {}

    @handle_model_errors
    def clear_memory(self, device: Optional[int] = None):
        """清理GPU内存"""
        if not TORCH_AVAILABLE or not torch.cuda.is_available():
            return

        try:
            if device is not None:
                with torch.cuda.device(device):
                    torch.cuda.empty_cache()
            else:
                torch.cuda.empty_cache()

            logger.debug(f"GPU memory cleared for device {device or 'all'}")
        except Exception as e:
            logger.error(f"Failed to clear GPU memory: {e}")

    def get_memory_snapshots(self) -> List[Dict[str, Any]]:
        """获取内存快照历史"""
        return self.memory_snapshots.copy()


class ResourceManager:
    """统一资源管理器"""

    def __init__(self, thresholds: Optional[ResourceThresholds] = None):
        self.monitor = ResourceMonitor(thresholds)
        self.file_manager = FileManager()
        self.gpu_manager = GPUMemoryManager()
        self.cleanup_callbacks: List[Callable[[], None]] = []
        self._shutdown_handlers_registered = False
        self._cleanup_completed = False
        
        # ✅ 增强：增加硬件同步锁，防止多模块并发（如 VLM + YOLO）抢占 GPU 引起 OOM
        self.hardware_sync_lock = threading.Lock()

        # 注册清理回调
        self._register_shutdown_handlers()

    def _register_shutdown_handlers(self):
        """注册关闭处理器"""
        if self._shutdown_handlers_registered:
            return

        if _running_under_pytest():
            self._shutdown_handlers_registered = True
            return

        import atexit
        import signal

        atexit.register(self.cleanup_all_resources)

        # 注册信号处理器
        for sig in [signal.SIGTERM, signal.SIGINT]:
            try:
                signal.signal(sig, self._signal_handler)
            except (ValueError, OSError):
                # 在某些环境中可能无法注册信号处理器
                pass

        self._shutdown_handlers_registered = True

    def _signal_handler(self, signum, frame):
        """信号处理器"""
        logger.info(f"Received signal {signum}, cleaning up resources...")
        self.cleanup_all_resources()
        sys.exit(0)

    def start_monitoring(self, interval: int = 30):
        """开始资源监控"""
        self.monitor.start_monitoring(interval)

    def stop_monitoring(self):
        """停止资源监控"""
        self.monitor.stop_monitoring()

    def add_cleanup_callback(self, callback: Callable[[], None]):
        """添加清理回调"""
        self.cleanup_callbacks.append(callback)

    def add_alert_callback(self, callback: Callable[[str, ResourceStats], None]):
        """添加告警回调"""
        self.monitor.add_alert_callback(callback)

    @contextmanager
    def managed_file(self, file_path: Union[str, Path], mode: str = "r", **kwargs):
        """托管文件上下文"""
        with self.file_manager.open_file(file_path, mode, **kwargs) as f:
            yield f

    @contextmanager
    def managed_gpu_memory(self, device: Optional[Union[str, int]] = None, exclusive: bool = True):
        """
        托管GPU内存上下文 (带硬件互斥锁)
        
        Args:
            device: 设备ID
            exclusive: 是否启用互斥访问（默认为True，防止并发抢占显存）
        """
        if exclusive:
            with self.hardware_sync_lock:
                with self.gpu_manager.gpu_memory_context(device) as dev:
                    yield dev
        else:
            with self.gpu_manager.gpu_memory_context(device) as dev:
                yield dev

    def trigger_cleanup(self, force_gc: bool = True):
        """触发资源清理"""
        _safe_shutdown_log("info", "Triggering resource cleanup")

        # 执行自定义清理回调
        for callback in self.cleanup_callbacks:
            try:
                callback()
            except Exception as e:
                _safe_shutdown_log("error", f"Cleanup callback failed: {e}")

        # 清理GPU内存
        if TORCH_AVAILABLE and torch.cuda.is_available():
            self.gpu_manager.clear_memory()

        # 强制垃圾回收
        if force_gc:
            collected = gc.collect()
            logger.debug(f"Garbage collection freed {collected} objects")

    def cleanup_all_resources(self):
        """清理所有资源"""
        if self._cleanup_completed:
            return

        self._cleanup_completed = True
        _safe_shutdown_log("info", "Cleaning up all resources")

        # 停止监控
        self.stop_monitoring()

        # 触发清理
        self.trigger_cleanup()

        # 强制关闭文件
        self.file_manager.force_close_all()

        _safe_shutdown_log("info", "Resource cleanup completed")

    def get_resource_summary(self) -> Dict[str, Any]:
        """获取资源摘要"""
        stats = self.monitor.get_current_stats()
        open_files = self.file_manager.get_open_files()

        summary = {
            "timestamp": datetime.now().isoformat(),
            "cpu_percent": stats.cpu_percent,
            "memory_percent": stats.memory_percent,
            "memory_used_gb": stats.memory_used / (1024**3),
            "memory_available_gb": stats.memory_available / (1024**3),
            "open_files_count": len(open_files),
            "thread_count": stats.thread_count,
            "monitoring_active": self.monitor.monitoring,
        }

        # 添加GPU信息
        if stats.gpu_stats:
            summary["gpu_count"] = len(stats.gpu_stats)
            summary["gpu_memory_used_gb"] = sum(gpu["memory_allocated"] for gpu in stats.gpu_stats) / (1024**3)
            summary["gpu_memory_total_gb"] = sum(gpu["memory_total"] for gpu in stats.gpu_stats) / (1024**3)

        # 添加磁盘信息
        if stats.disk_usage:
            summary["disk_usage_percent"] = stats.disk_usage.get("percent", 0)
            summary["disk_free_gb"] = stats.disk_usage.get("free", 0) / (1024**3)

        return summary


# 全局资源管理器实例
_global_resource_manager: Optional[ResourceManager] = None
_global_rm_lock = threading.Lock()

def get_resource_manager(thresholds: Optional[ResourceThresholds] = None) -> ResourceManager:
    """获取全局资源管理器实例（线程安全版）"""
    global _global_resource_manager

    if _global_resource_manager is None:
        with _global_rm_lock:
            if _global_resource_manager is None:
                _global_resource_manager = ResourceManager(thresholds)

    return _global_resource_manager


# 便捷函数
def managed_file(file_path: Union[str, Path], mode: str = "r", **kwargs):
    """便捷的文件管理上下文"""
    return get_resource_manager().managed_file(file_path, mode, **kwargs)


def managed_gpu_memory(device: Optional[Union[str, int]] = None):
    """便捷的GPU内存管理上下文"""
    return get_resource_manager().managed_gpu_memory(device)


def trigger_cleanup():
    """触发资源清理"""
    get_resource_manager().trigger_cleanup()


def start_resource_monitoring(interval: int = 30):
    """开始资源监控"""
    get_resource_manager().start_monitoring(interval)


def stop_resource_monitoring():
    """停止资源监控"""
    get_resource_manager().stop_monitoring()


# 示例使用
if __name__ == "__main__":
    # 创建资源管理器
    rm = ResourceManager()

    # 开始监控
    rm.start_monitoring(interval=10)

    # 添加告警回调
    def alert_handler(message: str, stats: ResourceStats):
        from yolov8.utils.common.standardized_logger import get_logger

        logger = get_logger(__name__)
        logger.warning(f"ALERT: {message}")
        print(f"ALERT: {message}")  # 保留print用于直接输出

    rm.add_alert_callback(alert_handler)

    # 测试文件管理
    with rm.managed_file("test.txt", "w") as f:
        f.write("Hello, World!")

    # 测试GPU内存管理（如果可用）
    if TORCH_AVAILABLE and torch.cuda.is_available():
        with rm.managed_gpu_memory() as device:
            # 分配一些GPU内存
            tensor = torch.randn(1000, 1000, device=device)
            logger.info(f"Allocated tensor on GPU {device}")
            print(f"Allocated tensor on GPU {device}")  # 保留print用于直接输出

    # 获取资源摘要
    summary = rm.get_resource_summary()
    logger.info("Resource Summary:")
    print("Resource Summary:")
    for key, value in summary.items():
        logger.info(f"  {key}: {value}")
        print(f"  {key}: {value}")

    # 清理资源
    time.sleep(2)
    rm.cleanup_all_resources()
