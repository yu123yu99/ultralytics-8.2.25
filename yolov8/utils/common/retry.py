#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
错误重试机制模块
提供指数退避重试装饰器和上下文管理器
"""

import time
import logging
from typing import Callable, ClassVar, Type, Tuple, Optional, Any, TypeVar, Dict
from functools import wraps
from enum import Enum

T = TypeVar("T")


class BackoffStrategy(Enum):
    """退避策略"""

    LINEAR = "linear"
    EXPONENTIAL = "exponential"
    FIXED = "fixed"


class RetryConfig:
    """重试配置"""

    # ✅ 新增：全局重试统计
    _global_retry_stats: ClassVar[dict[str, Any]] = {
        "total_retries": 0,
        "total_successes": 0,
        "total_failures": 0,
        "retry_by_exception": {},
    }

    @classmethod
    def get_global_statistics(cls) -> Dict[str, Any]:
        """
        获取全局重试统计信息（增强版：新增功能）

        Returns:
            统计字典
        """
        return cls._global_retry_stats.copy()

    @classmethod
    def reset_global_statistics(cls):
        """
        重置全局重试统计（增强版：新增功能）
        """
        cls._global_retry_stats = {
            "total_retries": 0,
            "total_successes": 0,
            "total_failures": 0,
            "retry_by_exception": {},
        }

    def __init__(
        self,
        max_attempts: int = 3,
        backoff: BackoffStrategy = BackoffStrategy.EXPONENTIAL,
        initial_delay: float = 1.0,
        max_delay: float = 60.0,
        retryable_exceptions: Optional[Tuple[Type[Exception], ...]] = None,
        on_retry: Optional[Callable[[int, Exception], None]] = None,
    ):
        """
        初始化重试配置

        Args:
            max_attempts: 最大尝试次数
            backoff: 退避策略
            initial_delay: 初始延迟（秒）
            max_delay: 最大延迟（秒）
            retryable_exceptions: 可重试的异常类型
            on_retry: 重试回调函数
        """
        self.max_attempts = max_attempts
        self.backoff = backoff
        self.initial_delay = initial_delay
        self.max_delay = max_delay
        self.retryable_exceptions = retryable_exceptions or (ConnectionError, TimeoutError, OSError, IOError)
        self.on_retry = on_retry


def retry(
    max_attempts: int = 3,
    backoff: str = "exponential",
    initial_delay: float = 1.0,
    max_delay: float = 60.0,
    retryable_exceptions: Optional[Tuple[Type[Exception], ...]] = None,
    on_retry: Optional[Callable[[int, Exception], None]] = None,
    logger: Optional[logging.Logger] = None,
):
    """
    重试装饰器

    Args:
        max_attempts: 最大尝试次数
        backoff: 退避策略（'linear', 'exponential', 'fixed'）
        initial_delay: 初始延迟（秒）
        max_delay: 最大延迟（秒）
        retryable_exceptions: 可重试的异常类型
        logger: 日志记录器

    Returns:
        装饰器函数
    """
    if isinstance(backoff, str):
        backoff = BackoffStrategy(backoff.lower())

    config = RetryConfig(
        max_attempts=max_attempts,
        backoff=backoff,
        initial_delay=initial_delay,
        max_delay=max_delay,
        retryable_exceptions=retryable_exceptions,
        on_retry=on_retry,
    )

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(*args, **kwargs) -> T:
            logger_instance = logger or logging.getLogger(__name__)
            last_exception = None

            for attempt in range(1, config.max_attempts + 1):
                try:
                    result = func(*args, **kwargs)
                    # ✅ 新增：更新成功统计
                    if attempt > 1:  # 只有重试后才统计
                        RetryConfig._global_retry_stats["total_successes"] += 1
                    return result
                except Exception as e:
                    last_exception = e

                    # ✅ 新增：更新重试统计
                    if attempt > 1:  # 重试时统计
                        RetryConfig._global_retry_stats["total_retries"] += 1
                        exc_type = type(e).__name__
                        RetryConfig._global_retry_stats["retry_by_exception"][exc_type] = (
                            RetryConfig._global_retry_stats["retry_by_exception"].get(exc_type, 0) + 1
                        )

                    # 检查是否可重试
                    if not isinstance(e, config.retryable_exceptions):
                        logger_instance.debug(f"异常不可重试: {type(e).__name__}")
                        if attempt > 1:
                            RetryConfig._global_retry_stats["total_failures"] += 1
                        raise

                    # 最后一次尝试，直接抛出异常
                    if attempt >= config.max_attempts:
                        RetryConfig._global_retry_stats["total_failures"] += 1
                        logger_instance.error(f"函数 {func.__name__} 重试 {config.max_attempts} 次后仍失败: {e}")
                        raise

                    # 计算延迟时间
                    delay = _calculate_delay(attempt, config)

                    logger_instance.warning(
                        f"函数 {func.__name__} 第 {attempt} 次尝试失败: {e}，" f"{delay:.2f}秒后重试..."
                    )

                    if config.on_retry:
                        try:
                            config.on_retry(attempt, e)
                        except Exception as _e:
                            logger_instance.debug("Retry callback failed: %s", _e, exc_info=True)
                    time.sleep(delay)

            # 理论上不会到达这里
            raise last_exception

        return wrapper

    return decorator


def _calculate_delay(attempt: int, config: RetryConfig) -> float:
    """
    计算延迟时间

    Args:
        attempt: 当前尝试次数（从1开始）
        config: 重试配置

    Returns:
        延迟时间（秒）
    """
    if config.backoff == BackoffStrategy.FIXED:
        delay = config.initial_delay
    elif config.backoff == BackoffStrategy.LINEAR:
        delay = config.initial_delay * attempt
    else:  # EXPONENTIAL
        delay = config.initial_delay * (2 ** (attempt - 1))

    return min(delay, config.max_delay)


class RetryContext:
    """
    重试上下文管理器
    可以在with语句中使用
    """

    def __init__(
        self,
        max_attempts: int = 3,
        backoff: BackoffStrategy = BackoffStrategy.EXPONENTIAL,
        initial_delay: float = 1.0,
        max_delay: float = 60.0,
        retryable_exceptions: Optional[Tuple[Type[Exception], ...]] = None,
        logger: Optional[logging.Logger] = None,
    ):
        """
        初始化重试上下文

        Args:
            max_attempts: 最大尝试次数
            backoff: 退避策略
            initial_delay: 初始延迟（秒）
            max_delay: 最大延迟（秒）
            retryable_exceptions: 可重试的异常类型
            logger: 日志记录器
        """
        self.config = RetryConfig(
            max_attempts=max_attempts,
            backoff=backoff,
            initial_delay=initial_delay,
            max_delay=max_delay,
            retryable_exceptions=retryable_exceptions,
        )
        self.logger = logger or logging.getLogger(__name__)
        self.attempt = 0

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is None:
            return False

        # 检查是否可重试
        if not isinstance(exc_val, self.config.retryable_exceptions):
            return False

        self.attempt += 1

        # 最后一次尝试，不抑制异常
        if self.attempt >= self.config.max_attempts:
            self.logger.error(f"重试 {self.config.max_attempts} 次后仍失败: {exc_val}")
            return False

        # 计算延迟并等待
        delay = _calculate_delay(self.attempt, self.config)
        self.logger.warning(f"第 {self.attempt} 次尝试失败: {exc_val}，" f"{delay:.2f}秒后重试...")

        time.sleep(delay)

        # 抑制异常，继续重试
        return True


def retry_call(
    func: Callable[..., T],
    *args,
    max_attempts: int = 3,
    backoff: str = "exponential",
    initial_delay: float = 1.0,
    max_delay: float = 60.0,
    retryable_exceptions: Optional[Tuple[Type[Exception], ...]] = None,
    logger: Optional[logging.Logger] = None,
    **kwargs,
) -> T:
    """
    调用函数并重试

    Args:
        func: 要调用的函数
        *args: 位置参数
        max_attempts: 最大尝试次数
        backoff: 退避策略
        initial_delay: 初始延迟（秒）
        max_delay: 最大延迟（秒）
        retryable_exceptions: 可重试的异常类型
        logger: 日志记录器
        **kwargs: 关键字参数

    Returns:
        函数返回值
    """
    if isinstance(backoff, str):
        backoff = BackoffStrategy(backoff.lower())

    config = RetryConfig(
        max_attempts=max_attempts,
        backoff=backoff,
        initial_delay=initial_delay,
        max_delay=max_delay,
        retryable_exceptions=retryable_exceptions,
    )

    logger_instance = logger or logging.getLogger(__name__)
    last_exception = None

    for attempt in range(1, config.max_attempts + 1):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            last_exception = e

            if not isinstance(e, config.retryable_exceptions):
                raise

            if attempt >= config.max_attempts:
                logger_instance.error(f"函数 {func.__name__} 重试 {config.max_attempts} 次后仍失败: {e}")
                raise

            delay = _calculate_delay(attempt, config)
            logger_instance.warning(f"函数 {func.__name__} 第 {attempt} 次尝试失败: {e}，" f"{delay:.2f}秒后重试...")
            time.sleep(delay)

    raise last_exception


if __name__ == "__main__":
    # 测试重试机制
    import logging

    logging.basicConfig(level=logging.INFO)

    @retry(max_attempts=3, initial_delay=0.1)
    def test_function(should_fail: bool = True):
        if should_fail:
            raise ConnectionError("模拟连接错误")
        return "成功"

    try:
        result = test_function(should_fail=True)
        from yolov8.utils.common.standardized_logger import get_logger

        logger = get_logger(__name__)
        logger.info(f"结果: {result}")
        print(f"结果: {result}")  # 保留print用于直接输出
    except Exception as e:
        from yolov8.utils.common.standardized_logger import get_logger

        logger = get_logger(__name__)
        logger.error(f"最终失败: {e}")
        print(f"最终失败: {e}")  # 保留print用于直接输出
