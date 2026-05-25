#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
系统诊断模块
提供系统诊断信息收集和格式化功能
"""

import platform
import sys
from typing import Dict, Any
from pathlib import Path


def collect_diagnostics() -> Dict[str, Any]:
    """
    收集系统诊断信息
    
    Returns:
        包含系统诊断信息的字典
    """
    diagnostics = {
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "python": {
            "version": sys.version,
            "executable": sys.executable,
            "path": sys.path[:5],  # 只显示前5个路径
        },
        "project": {
            "cwd": str(Path.cwd()),
        },
    }
    
    # GPU 信息
    try:
        import torch
        diagnostics["gpu"] = {
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
            "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
    except ImportError:
        diagnostics["gpu"] = {"error": "PyTorch not installed"}
    
    # 内存信息
    try:
        import psutil
        mem = psutil.virtual_memory()
        diagnostics["memory"] = {
            "total_gb": round(mem.total / (1024**3), 2),
            "available_gb": round(mem.available / (1024**3), 2),
            "percent_used": mem.percent,
        }
    except ImportError:
        diagnostics["memory"] = {"error": "psutil not installed"}
    
    return diagnostics


def format_diagnostics_for_cli(diagnostics: Dict[str, Any] = None) -> str:
    """
    将诊断信息格式化为CLI友好的字符串
    
    Args:
        diagnostics: 诊断信息字典，如果为None则自动收集
        
    Returns:
        格式化后的字符串
    """
    if diagnostics is None:
        diagnostics = collect_diagnostics()
    
    lines = ["=" * 50, "系统诊断信息", "=" * 50, ""]
    
    # 平台信息
    platform_info = diagnostics.get("platform", {})
    lines.append("📌 平台信息:")
    lines.append(f"  系统: {platform_info.get('system', 'N/A')} {platform_info.get('release', '')}")
    lines.append(f"  架构: {platform_info.get('machine', 'N/A')}")
    lines.append("")
    
    # Python 信息
    python_info = diagnostics.get("python", {})
    lines.append("🐍 Python 环境:")
    lines.append(f"  版本: {python_info.get('version', 'N/A').split()[0]}")
    lines.append(f"  解释器: {python_info.get('executable', 'N/A')}")
    lines.append("")
    
    # GPU 信息
    gpu_info = diagnostics.get("gpu", {})
    lines.append("🎮 GPU 信息:")
    if "error" in gpu_info:
        lines.append(f"  {gpu_info['error']}")
    else:
        lines.append(f"  CUDA 可用: {'是' if gpu_info.get('cuda_available') else '否'}")
        if gpu_info.get('cuda_available'):
            lines.append(f"  CUDA 版本: {gpu_info.get('cuda_version', 'N/A')}")
            lines.append(f"  设备名称: {gpu_info.get('device_name', 'N/A')}")
    lines.append("")
    
    # 内存信息
    memory_info = diagnostics.get("memory", {})
    lines.append("💾 内存信息:")
    if "error" in memory_info:
        lines.append(f"  {memory_info['error']}")
    else:
        lines.append(f"  总计: {memory_info.get('total_gb', 'N/A')} GB")
        lines.append(f"  可用: {memory_info.get('available_gb', 'N/A')} GB")
        lines.append(f"  使用率: {memory_info.get('percent_used', 'N/A')}%")
    
    lines.append("")
    lines.append("=" * 50)
    
    return "\n".join(lines)


__all__ = ["collect_diagnostics", "format_diagnostics_for_cli"]
