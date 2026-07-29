#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
工作流工具函数（从 core/workflow.py 抽离）

目标：
- 提供通用、可复用的工具函数
- 避免 import 时就触发 init_common_modules（使用惰性获取 logger）
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional, Sequence, Union

from yolov8.utils.common.process_utils import prepare_subprocess_command
from yolov8.utils.common_init import init_common_modules

_CTX = None


def _get_ctx():
    global _CTX
    if _CTX is None:
        _CTX = init_common_modules()
    return _CTX  # (config, logger, path_helper)


def run_command(
    command: Union[str, Sequence[str]],
    shell: bool = False,
    timeout: Optional[int] = None,
) -> bool:
    """
    运行命令并返回结果（支持超时）
    """
    _, logger, _ = _get_ctx()
    if not command:
        if logger:
            logger.error("命令为空")
        return False
    if shell:
        if logger:
            logger.error("出于安全原因不允许通过 shell 执行命令")
        return False

    if logger:
        logger.info(f"执行命令: {command}")

    try:
        arguments = prepare_subprocess_command(command)
        result = subprocess.run(  # noqa: S603 - executable resolved above
            arguments,
            shell=False,
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
            check=False,
        )

        if result.returncode == 0:
            if logger:
                logger.info("命令执行成功")
            return True

        if logger:
            logger.error(f"命令执行失败: {result.stderr}")
        return False

    except subprocess.TimeoutExpired:
        if logger:
            logger.error("命令执行超时")
        return False
    except Exception as e:
        if logger:
            logger.error(f"命令执行异常: {str(e)}")
        return False


def create_directory(path: str) -> bool:
    """
    创建目录
    """
    _, logger, _ = _get_ctx()
    if not isinstance(path, (str, Path)) or not str(path).strip():
        if logger:
            logger.error("目录路径为空")
        return False
    try:
        from yolov8.utils.common.file import ensure_dir_exists

        ensure_dir_exists(path, create=True)
        return True
    except Exception as e:
        if logger:
            logger.error(f"创建目录失败: {path}, 错误: {e}")
        return False


def check_file_exists(path: Union[str, Path]) -> bool:
    """
    检查文件是否存在
    """
    if not isinstance(path, (str, Path)) or not str(path).strip():
        return False
    from yolov8.utils.common.file import ensure_file_exists

    try:
        return ensure_file_exists(path, raise_error=False)
    except Exception:
        return False


__all__ = ["run_command", "create_directory", "check_file_exists"]
