#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
速率限制器模块
提供请求速率限制功能
"""

import time
import logging
from typing import Dict, Optional, Any
from collections import deque
from threading import Lock


class RateLimiter:
    """
    速率限制器
    限制请求速率
    """

    def __init__(self, max_requests: int = 100, time_window: float = 60.0, logger: Optional[logging.Logger] = None):
        """
        初始化速率限制器

        Args:
            max_requests: 时间窗口内最大请求数
            time_window: 时间窗口（秒）
            logger: 日志记录器
        """
        self.logger = logger or logging.getLogger(__name__)
        self.max_requests = max_requests
        self.time_window = time_window

        # 请求时间戳队列
        self._request_times: deque = deque()
        self._lock = Lock()

        # ✅ 新增：限制统计
        self._total_requests = 0
        self._allowed_requests = 0
        self._blocked_requests = 0

    def is_allowed(self, identifier: Optional[str] = None) -> bool:
        """
        检查是否允许请求

        Args:
            identifier: 请求标识符（用于多用户场景）

        Returns:
            是否允许
        """
        self._total_requests += 1

        with self._lock:
            now = time.time()

            # 清理过期的时间戳
            while self._request_times and self._request_times[0] < now - self.time_window:
                self._request_times.popleft()

            # 检查是否超过限制
            if len(self._request_times) >= self.max_requests:
                self._blocked_requests += 1
                return False

            # 记录请求时间
            self._request_times.append(now)
            self._allowed_requests += 1
            return True

    def wait_if_needed(self, identifier: Optional[str] = None) -> float:
        """
        如果需要，等待直到允许请求

        Args:
            identifier: 请求标识符

        Returns:
            等待的时间（秒）
        """
        wait_time = 0.0

        while not self.is_allowed(identifier):
            with self._lock:
                if self._request_times:
                    oldest_time = self._request_times[0]
                    wait_time = self.time_window - (time.time() - oldest_time) + 0.1
                    if wait_time > 0:
                        time.sleep(wait_time)

        return wait_time

    def reset(self):
        """重置限制器"""
        with self._lock:
            self._request_times.clear()
        self.logger.info("速率限制器已重置")

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取限制统计信息

        Returns:
            统计字典
        """
        with self._lock:
            current_requests = len(self._request_times)

        return {
            "total_requests": self._total_requests,
            "allowed_requests": self._allowed_requests,
            "blocked_requests": self._blocked_requests,
            "current_requests_in_window": current_requests,
            "max_requests": self.max_requests,
            "time_window": self.time_window,
            "block_rate": self._blocked_requests / self._total_requests if self._total_requests > 0 else 0.0,
        }

    def reset_statistics(self):
        """重置统计信息"""
        self._total_requests = 0
        self._allowed_requests = 0
        self._blocked_requests = 0
        self.logger.info("速率限制器统计信息已重置。")

    def __enter__(self):
        """上下文管理器入口"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口"""
        if self.logger:
            self.logger.info("速率限制器退出。")
        return False


def create_rate_limiter(
    max_requests: int = 100, time_window: float = 60.0, logger: Optional[logging.Logger] = None
) -> RateLimiter:
    """
    创建速率限制器实例

    Args:
        max_requests: 时间窗口内最大请求数
        time_window: 时间窗口（秒）
        logger: 日志记录器

    Returns:
        RateLimiter实例
    """
    return RateLimiter(max_requests, time_window, logger)
