#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
硬件信息获取模块
提供CPU、内存、存储信息获取功能
"""
import os
import platform
from typing import Dict, Optional
from yolov8.utils.common.standardized_logger import get_logger

logger = get_logger(__name__)


def get_cpu_info(cached_cpu_info: Optional[Dict] = None) -> Dict[str, any]:
    """
    获取CPU详细信息（带缓存）
    
    Args:
        cached_cpu_info: 缓存的CPU信息（可选）
    
    Returns:
        CPU信息字典，包含: brand, cores, threads
    """
    # 如果有缓存，直接返回
    if cached_cpu_info is not None:
        return cached_cpu_info
    
    cpu_info = {"brand": "Unknown", "cores": 1, "threads": 1}
    
    try:
        # 获取CPU品牌信息
        if platform.system() == "Linux":
            with open("/proc/cpuinfo", "r") as f:
                cpuinfo = f.read()
                for line in cpuinfo.split("\n"):
                    if "model name" in line:
                        cpu_info["brand"] = line.split(":")[1].strip()
                        break
        elif platform.system() == "Windows":
            import subprocess

            from yolov8.utils.common.process_utils import resolve_executable
            
            try:
                # 使用更安全的方式获取CPU信息，避免栈溢出
                wmic = resolve_executable(
                    "wmic", windows_system_subdir="System32/wbem"
                )
                result = subprocess.run(  # noqa: S603 - trusted Windows utility
                    [wmic, "cpu", "get", "name"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    creationflags=subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0,
                    check=False,
                )
                if result.returncode == 0 and result.stdout:
                    lines = result.stdout.strip().split("\n")
                    if len(lines) > 1:
                        cpu_info["brand"] = lines[1].strip()
            except Exception as e:
                logger.debug(f"通过wmic获取CPU信息失败: {e}")
                # 尝试使用platform模块作为备选
                try:
                    cpu_info["brand"] = platform.processor()
                except Exception as exc:
                    logger.debug("通过platform.processor获取CPU信息失败: %s", exc, exc_info=True)
        elif platform.system() == "Darwin":  # macOS
            import subprocess

            from yolov8.utils.common.process_utils import resolve_executable

            sysctl = resolve_executable("sysctl")
            result = subprocess.run(  # noqa: S603 - resolved executable, fixed arguments
                [sysctl, "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5, check=True
            )
            cpu_info["brand"] = result.stdout.strip()
    except Exception as e:
        logger.debug(f"获取CPU品牌信息失败，使用默认值: {e}")
    
    try:
        # 获取CPU核心数和线程数
        cpu_info["cores"] = os.cpu_count() or 1
        # 在Linux系统上尝试获取物理核心数
        if platform.system() == "Linux":
            try:
                with open("/proc/cpuinfo", "r") as f:
                    cores = set()
                    physical_id = None
                    for line in f.readlines():
                        if "physical id" in line:
                            physical_id = line.split(":")[1].strip()
                        if "core id" in line:
                            core_id = line.split(":")[1].strip()
                            if physical_id is not None:
                                cores.add((physical_id, core_id))
                    if cores:
                        cpu_info["cores"] = len(cores)
            except Exception as e:
                logger.debug(f"解析Linux物理核心数失败，忽略并继续: {e}")
        
        # 线程数 = 逻辑CPU数
        cpu_info["threads"] = os.cpu_count() or 1
    except Exception as e:
        logger.debug(f"获取CPU核心/线程数失败，使用默认值: {e}")
    
    return cpu_info


def get_memory_info(cached_memory_info: Optional[Dict] = None) -> Dict[str, float]:
    """
    获取内存详细信息（带缓存）
    
    Args:
        cached_memory_info: 缓存的内存信息（可选）
    
    Returns:
        内存信息字典，包含: total_gb, available_gb
    """
    # 如果有缓存，直接返回
    if cached_memory_info is not None:
        return cached_memory_info
    
    memory_info = {"total_gb": 0, "available_gb": 0}
    
    try:
        import psutil
        
        mem = psutil.virtual_memory()
        memory_info["total_gb"] = round(mem.total / (1024**3), 1)
        memory_info["available_gb"] = round(mem.available / (1024**3), 1)
    except ImportError:
        # 尝试不使用psutil获取内存信息
        if platform.system() == "Linux":
            try:
                with open("/proc/meminfo", "r") as f:
                    for line in f.readlines():
                        if line.startswith("MemTotal:"):
                            total_kb = int(line.split()[1])
                            memory_info["total_gb"] = round(total_kb / (1024**2), 1)
                        if line.startswith("MemAvailable:"):
                            available_kb = int(line.split()[1])
                            memory_info["available_gb"] = round(available_kb / (1024**2), 1)
            except Exception as e:
                logger.debug(f"解析/proc/meminfo 失败，使用默认值: {e}")
    except Exception as e:
        logger.debug(f"获取内存信息失败，使用默认值: {e}")
    
    return memory_info


def get_storage_info() -> Dict[str, float]:
    """
    获取存储信息
    
    Returns:
        存储信息字典，包含: total_gb, available_gb
    """
    storage_info = {"total_gb": 0, "available_gb": 0}
    
    try:
        import psutil
        
        disk = psutil.disk_usage("/")
        storage_info["total_gb"] = round(disk.total / (1024**3), 1)
        storage_info["available_gb"] = round(disk.free / (1024**3), 1)
    except ImportError:
        # 尝试不使用psutil获取存储信息
        if platform.system() == "Linux":
            try:
                import subprocess

                from yolov8.utils.common.process_utils import resolve_executable

                df = resolve_executable("df")
                result = subprocess.run(  # noqa: S603 - resolved executable, fixed arguments
                    [df, "-h", "/"], capture_output=True, text=True, timeout=5, check=True
                )
                lines = result.stdout.split("\n")
                if len(lines) > 1:
                    parts = lines[1].split()
                    if len(parts) >= 4:
                        storage_info["total_gb"] = float(parts[1].replace("G", ""))
                        storage_info["available_gb"] = float(parts[3].replace("G", ""))
            except Exception as e:
                logger.debug(f"通过df获取存储信息失败，使用默认值: {e}")
    except Exception as e:
        logger.debug(f"获取存储信息失败，使用默认值: {e}")
    
    return storage_info
