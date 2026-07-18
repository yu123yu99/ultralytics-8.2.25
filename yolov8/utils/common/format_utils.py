#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
格式化工具模块
提供统一的数据格式化功能（时间、文件大小、性能指标等）
"""

import time
from datetime import datetime
from typing import Union, Optional, List, Dict, Any
from pathlib import Path


def format_timestamp(timestamp: Optional[float] = None, format_str: str = "%Y-%m-%d %H:%M:%S") -> str:
    """
    格式化时间戳（增强版：新增功能）

    Args:
        timestamp: 时间戳（None则使用当前时间）
        format_str: 格式化字符串

    Returns:
        格式化后的时间字符串
    """
    if timestamp is None:
        timestamp = time.time()
    return datetime.fromtimestamp(timestamp).strftime(format_str)


def format_duration(seconds: float, precision: int = 2) -> str:
    """
    格式化持续时间（增强版：新增功能）

    Args:
        seconds: 秒数
        precision: 小数精度

    Returns:
        格式化后的持续时间字符串（如 "1h 23m 45.67s"）
    """
    if seconds < 0:
        return "0s"

    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60

    parts = []
    if hours > 0:
        parts.append(f"{hours}h")
    if minutes > 0:
        parts.append(f"{minutes}m")
    if secs > 0 or len(parts) == 0:
        parts.append(f"{secs:.{precision}f}s")

    return " ".join(parts)


def format_file_size(size_bytes: int, binary: bool = True) -> str:
    """
    格式化文件大小（增强版：新增功能）

    Args:
        size_bytes: 文件大小（字节）
        binary: 是否使用二进制单位（1024）或十进制单位（1000）

    Returns:
        格式化后的文件大小字符串（如 "1.5 MB"）
    """
    if size_bytes < 0:
        return "0 B"

    base = 1024 if binary else 1000
    units = (
        ["B", "KiB", "MiB", "GiB", "TiB", "PiB"]
        if binary
        else ["B", "KB", "MB", "GB", "TB", "PB"]
    )

    if size_bytes == 0:
        return "0 B"

    unit_index = 0
    size = float(size_bytes)

    while size >= base and unit_index < len(units) - 1:
        size /= base
        unit_index += 1

    # 格式化：如果小于1，保留2位小数；否则保留1位小数
    if size < 1:
        return f"{size:.2f} {units[unit_index]}"
    else:
        return f"{size:.1f} {units[unit_index]}"


def format_percentage(value: float, total: float, precision: int = 1) -> str:
    """
    格式化百分比（增强版：新增功能）

    Args:
        value: 值
        total: 总值
        precision: 小数精度

    Returns:
        格式化后的百分比字符串（如 "45.2%"）
    """
    if total == 0:
        return "0.0%"
    percentage = (value / total) * 100
    return f"{percentage:.{precision}f}%"


def format_fps(fps: float, precision: int = 2) -> str:
    """
    格式化FPS（增强版：新增功能）

    Args:
        fps: 帧率
        precision: 小数精度

    Returns:
        格式化后的FPS字符串（如 "30.00 FPS"）
    """
    return f"{fps:.{precision}f} FPS"


def format_number(num: Union[int, float], precision: int = 0) -> str:
    """
    格式化数字（增强版：新增功能）

    Args:
        num: 数字
        precision: 小数精度

    Returns:
        格式化后的数字字符串（如 "1,234.56"）
    """
    if precision == 0:
        return f"{int(num):,}"
    else:
        return f"{num:,.{precision}f}"


def format_path(path: Union[str, Path], max_length: int = 60) -> str:
    """
    格式化路径（增强版：新增功能）

    Args:
        path: 路径
        max_length: 最大显示长度

    Returns:
        格式化后的路径字符串（过长时截断）
    """
    path_str = str(path)
    if len(path_str) <= max_length:
        return path_str

    # 截断并添加省略号
    return "..." + path_str[-(max_length - 3) :]


def format_progress(current: int, total: int, show_percentage: bool = True) -> str:
    """
    格式化进度（增强版：新增功能）

    Args:
        current: 当前值
        total: 总值
        show_percentage: 是否显示百分比

    Returns:
        格式化后的进度字符串（如 "100/200 (50.0%)"）
    """
    if show_percentage:
        percentage = format_percentage(current, total)
        return f"{current}/{total} ({percentage})"
    else:
        return f"{current}/{total}"


def format_list(items: List[Any], max_items: int = 5, separator: str = ", ") -> str:
    """
    格式化列表（增强版：新增功能）

    Args:
        items: 项目列表
        max_items: 最大显示项目数
        separator: 分隔符

    Returns:
        格式化后的列表字符串（如 "item1, item2, ... (5 more)"）
    """
    if len(items) <= max_items:
        return separator.join(str(item) for item in items)
    else:
        displayed = items[:max_items]
        remaining = len(items) - max_items
        return separator.join(str(item) for item in displayed) + f" ... ({remaining} more)"


def format_dict(data: Dict[str, Any], max_items: int = 10, indent: int = 2) -> str:
    """
    格式化字典（增强版：新增功能）

    Args:
        data: 字典数据
        max_items: 最大显示项目数
        indent: 缩进空格数

    Returns:
        格式化后的字典字符串
    """
    if len(data) <= max_items:
        lines = []
        for key, value in data.items():
            lines.append(f"{' ' * indent}{key}: {value}")
        return "\n".join(lines)
    else:
        lines = []
        items = list(data.items())[:max_items]
        for key, value in items:
            lines.append(f"{' ' * indent}{key}: {value}")
        lines.append(f"{' ' * indent}... ({len(data) - max_items} more items)")
        return "\n".join(lines)
