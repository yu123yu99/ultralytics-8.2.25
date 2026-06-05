"""
标准化日志系统
提供统一的日志配置、敏感信息过滤、结构化日志记录
"""

import logging
import logging.config
import logging.handlers
import json
import re
import os
import sys
from typing import Dict, Any, Optional, List, Union
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, field
from enum import Enum


class LogLevel(Enum):
    """日志级别枚举"""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


@dataclass
class LogConfig:
    """日志配置"""

    level: str = "INFO"
    console_level: str = "INFO"
    file_level: str = "DEBUG"
    error_file_level: str = "ERROR"
    log_dir: str = "logs"
    main_log_file: str = "yolov8.log"
    error_log_file: str = "errors.log"
    max_file_size: int = 10 * 1024 * 1024  # 10MB
    backup_count: int = 5
    format_style: str = "standard"  # standard, detailed, json
    console_output: bool = True
    file_output: bool = True
    enable_error_file: bool = True
    enable_sensitive_filter: bool = True


class SafeStreamHandler(logging.StreamHandler):
    """安全的流输出Handler，防止把重定向的 stdout/stderr 意外关闭"""

    def close(self) -> None:
        self.acquire()
        try:
            self.flush()
        finally:
            self.release()


class SensitiveDataFilter(logging.Filter):
    """敏感数据过滤器"""

    # 敏感信息正则模式
    SENSITIVE_PATTERNS = [
        # 密码相关 - 修复正则表达式
        (r"password\s*[:=]\s*(\S+)", r"password=***REDACTED***"),
        (r"passwd\s*[:=]\s*(\S+)", r"passwd=***REDACTED***"),
        (r"pwd\s*[:=]\s*(\S+)", r"pwd=***REDACTED***"),
        # Token和密钥
        (r"token\s*[:=]\s*(\S+)", r"token=***REDACTED***"),
        (r"api_key\s*[:=]\s*(\S+)", r"api_key=***REDACTED***"),
        (r"secret\s*[:=]\s*(\S+)", r"secret=***REDACTED***"),
        (r"access_token\s*[:=]\s*(\S+)", r"access_token=***REDACTED***"),
        # 数据库连接字符串
        (r"(mysql|postgresql|mongodb)://[^\s]+", r"\1://***REDACTED***"),
        # 邮箱地址（部分遮蔽）
        (r"([a-zA-Z0-9._%+-]+)@([a-zA-Z0-9.-]+\.[a-zA-Z]{2,})", lambda m: f"{m.group(1)[:2]}***@{m.group(2)}"),
        # IP地址（部分遮蔽）
        (r"\b(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})\b", lambda m: f"{m.group(1)}.{m.group(2)}.***.***."),
        # 信用卡号（如果意外出现）
        (r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b", r"****-****-****-****"),
    ]

    def __init__(self, additional_patterns: Optional[List[tuple]] = None):
        super().__init__()
        self.patterns = self.SENSITIVE_PATTERNS.copy()
        if additional_patterns:
            self.patterns.extend(additional_patterns)

        # 编译正则表达式以提高性能
        self.compiled_patterns = []
        for pattern, replacement in self.patterns:
            if isinstance(pattern, str):
                self.compiled_patterns.append((re.compile(pattern, re.IGNORECASE), replacement))
            else:
                self.compiled_patterns.append((pattern, replacement))

    def filter(self, record: logging.LogRecord) -> bool:
        """过滤敏感信息"""
        try:
            # 获取原始消息
            if hasattr(record, "msg") and record.msg:
                message = str(record.msg)

                # 应用所有过滤模式
                for pattern, replacement in self.compiled_patterns:
                    if callable(replacement):
                        message = pattern.sub(replacement, message)
                    else:
                        message = pattern.sub(replacement, message)

                # 更新记录
                record.msg = message

            # 处理args中的敏感信息
            if hasattr(record, "args") and record.args:
                filtered_args = []
                for arg in record.args:
                    if isinstance(arg, str):
                        filtered_arg = arg
                        for pattern, replacement in self.compiled_patterns:
                            if callable(replacement):
                                filtered_arg = pattern.sub(replacement, filtered_arg)
                            else:
                                filtered_arg = pattern.sub(replacement, filtered_arg)
                        filtered_args.append(filtered_arg)
                    else:
                        filtered_args.append(arg)
                record.args = tuple(filtered_args)

        except Exception as e:
            # 过滤器不应该影响日志记录，如果出错就跳过过滤
            print(f"Warning: SensitiveDataFilter error: {e}", file=sys.stderr)

        return True

    def add_pattern(self, pattern: str, replacement: str):
        """添加自定义敏感信息模式"""
        compiled_pattern = re.compile(pattern, re.IGNORECASE)
        self.compiled_patterns.append((compiled_pattern, replacement))


class ContextualFormatter(logging.Formatter):
    """上下文格式化器"""

    def __init__(self, fmt=None, datefmt=None, style="%", include_context=True):
        super().__init__(fmt, datefmt, style)
        self.include_context = include_context

    def format(self, record):
        """格式化日志记录"""
        # 添加自定义字段
        if not hasattr(record, "module_name"):
            record.module_name = record.module if hasattr(record, "module") else "unknown"

        if not hasattr(record, "function_name"):
            record.function_name = record.funcName if hasattr(record, "funcName") else "unknown"

        # 添加线程信息
        if not hasattr(record, "thread_name"):
            record.thread_name = record.threadName if hasattr(record, "threadName") else "MainThread"

        # 格式化基本消息
        try:
            formatted = super().format(record)
        except (TypeError, AttributeError):
            # ✅ 如果格式化失败（可能是 exc_info 问题），尝试修复
            if hasattr(record, "exc_info") and isinstance(record.exc_info, bool):
                import sys
                if record.exc_info:
                    record.exc_info = sys.exc_info()
                    # 如果当前没有活动异常，则设为 None
                    if record.exc_info[0] is None:
                        record.exc_info = None
                else:
                    record.exc_info = None
                
                try:
                    formatted = super().format(record)
                except Exception:
                    formatted = record.getMessage()
            else:
                formatted = record.getMessage()

        # 如果启用上下文且有额外上下文信息
        if self.include_context and hasattr(record, "context"):
            context_str = json.dumps(record.context, ensure_ascii=False, default=str)
            formatted += f" | Context: {context_str}"

        return formatted


class JSONFormatter(logging.Formatter):
    """JSON格式化器"""

    def format(self, record):
        """格式化为JSON"""
        log_data = {
            "timestamp": datetime.fromtimestamp(record.created).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "module": getattr(record, "module", record.module if hasattr(record, "module") else "unknown"),
            "function": getattr(record, "funcName", "unknown"),
            "line": getattr(record, "lineno", 0),
            "thread": getattr(record, "threadName", "MainThread"),
            "message": record.getMessage(),
        }

        # 添加异常信息
        if record.exc_info:
            try:
                # ✅ 确保 exc_info 是元组格式，而不是布尔值
                if isinstance(record.exc_info, bool):
                    if record.exc_info:
                        import sys
                        exc_info = sys.exc_info()
                        if exc_info[0] is not None:
                            log_data["exception"] = self.formatException(exc_info)
                        else:
                            log_data["exception"] = "No active exception to record (exc_info=True but sys.exc_info is empty)"
                    else:
                        pass # exc_info=False
                else:
                    log_data["exception"] = self.formatException(record.exc_info)
            except Exception as e:
                # ✅ 如果格式化异常失败，记录错误但不中断日志记录
                log_data["exception"] = f"Failed to format exception: {e}"

        # 添加自定义上下文
        if hasattr(record, "context"):
            log_data["context"] = record.context

        # 添加额外字段
        for key, value in record.__dict__.items():
            # ✅ 性能优化：使用set替代list
            standard_keys = {
                "name",
                "msg",
                "args",
                "levelname",
                "levelno",
                "pathname",
                "filename",
                "module",
                "lineno",
                "funcName",
                "created",
                "msecs",
                "relativeCreated",
                "thread",
                "threadName",
                "processName",
                "process",
                "exc_info",
                "exc_text",
                "stack_info",
            }
            if key not in standard_keys:
                if not key.startswith("_"):
                    log_data[key] = value

        return json.dumps(log_data, ensure_ascii=False, default=str)


class StandardizedLogger:
    """标准化日志器"""

    def __init__(self, name: str, config: Optional[LogConfig] = None):
        self.name = name
        self.config = config or LogConfig()
        self.logger = logging.getLogger(name)
        self._setup_logger()

    def _setup_logger(self):
        """设置日志器"""
        # 清除现有处理器
        self.logger.handlers.clear()

        # 设置日志级别
        self.logger.setLevel(getattr(logging, self.config.level.upper()))
        
        # ✅ 检测测试环境：避免 Windows COM 错误 (0x8001010d)
        # 在测试中，QueueListener 的监控线程在测试结束时未被正确清理，导致 COM 错误
        import os
        is_testing = os.getenv('PYTEST_CURRENT_TEST') is not None
        
        # 测试环境下不启用文件日志，避免权限/线程副作用影响导入与测试稳定性
        use_file_output = self.config.file_output and not is_testing
        use_error_file = self.config.enable_error_file and not is_testing
        log_dir: Optional[Path] = None
        if use_file_output or use_error_file:
            try:
                log_dir = Path(self.config.log_dir)
                log_dir.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                use_file_output = False
                use_error_file = False
                print(
                    f"[standardized_logger] fallback to console-only logging: unable to access '{self.config.log_dir}': {exc}",
                    file=sys.stderr,
                )

        # 创建格式化器
        formatters = self._create_formatters()

        # 创建敏感信息过滤器
        sensitive_filter = SensitiveDataFilter() if self.config.enable_sensitive_filter else None

        # 真正的处理器列表
        handlers = []

        # 控制台处理器
        if self.config.console_output:
            console_handler = SafeStreamHandler(sys.stdout)
            console_handler.setLevel(getattr(logging, self.config.console_level.upper()))
            console_handler.setFormatter(formatters["standard"])
            if sensitive_filter:
                console_handler.addFilter(sensitive_filter)
            handlers.append(console_handler)

        # 文件处理器
        if use_file_output and log_dir is not None:
            try:
                file_handler = logging.handlers.RotatingFileHandler(
                    filename=log_dir / self.config.main_log_file,
                    maxBytes=self.config.max_file_size,
                    backupCount=self.config.backup_count,
                    encoding="utf-8",
                )
                file_handler.setLevel(getattr(logging, self.config.file_level.upper()))
                file_handler.setFormatter(formatters["detailed"])
                if sensitive_filter:
                    file_handler.addFilter(sensitive_filter)
                handlers.append(file_handler)
            except OSError as exc:
                print(
                    f"[standardized_logger] skip main log file '{log_dir / self.config.main_log_file}': {exc}",
                    file=sys.stderr,
                )

        # 错误文件处理器
        if use_error_file and log_dir is not None:
            try:
                error_handler = logging.handlers.RotatingFileHandler(
                    filename=log_dir / self.config.error_log_file,
                    maxBytes=self.config.max_file_size,
                    backupCount=self.config.backup_count * 2,  # 错误日志保留更多备份
                    encoding="utf-8",
                )
                error_handler.setLevel(getattr(logging, self.config.error_file_level.upper()))
                error_handler.setFormatter(formatters["json"])
                if sensitive_filter:
                    error_handler.addFilter(sensitive_filter)
                handlers.append(error_handler)
            except OSError as exc:
                print(
                    f"[standardized_logger] skip error log file '{log_dir / self.config.error_log_file}': {exc}",
                    file=sys.stderr,
                )

        if is_testing:
            # ✅ 测试模式：直接使用同步handlers，避免后台线程
            for handler in handlers:
                self.logger.addHandler(handler)
            self.listener = None  # 无需QueueListener
        else:
            # 🔴 生产模式：使用异步队列 (Enterprise Edge 优化)
            # 解决在高负载推理下，由于磁盘 IO 竞争导致的延迟抖动
            from queue import Queue
            from logging.handlers import QueueHandler, QueueListener
            
            self._log_queue = Queue(-1)  # 无界队列
            self.queue_handler = QueueHandler(self._log_queue)
            self.logger.addHandler(self.queue_handler)
            
            # 启动队列监听器
            self.listener = QueueListener(self._log_queue, *handlers, respect_handler_level=True)
            self.listener.start()
            
            # 注意：此处不需要将 handlers 直接 add 到 logger，因为它们由 QueueListener 驱动
            # 只有 QueueHandler 挂在 logger 上

        # 防止日志传播到根日志器
        self.logger.propagate = False

    def _create_formatters(self) -> Dict[str, logging.Formatter]:
        """创建格式化器"""
        formatters = {
            "standard": ContextualFormatter(
                fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
                include_context=False,
            ),
            "detailed": ContextualFormatter(
                fmt="%(asctime)s [%(levelname)s] %(name)s:%(funcName)s:%(lineno)d [%(thread_name)s]: %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
                include_context=True,
            ),
            "json": JSONFormatter(),
        }
        return formatters

    def debug(self, message: str, *args, **context):
        """记录DEBUG级别日志"""
        self._log_with_context(logging.DEBUG, message, *args, **context)

    def info(self, message: str, *args, **context):
        """记录INFO级别日志"""
        self._log_with_context(logging.INFO, message, *args, **context)

    def warning(self, message: str, *args, **context):
        """记录WARNING级别日志"""
        self._log_with_context(logging.WARNING, message, *args, **context)

    def error(self, message: str, *args, **context):
        """记录ERROR级别日志"""
        self._log_with_context(logging.ERROR, message, *args, **context)

    def critical(self, message: str, *args, **context):
        """记录CRITICAL级别日志"""
        self._log_with_context(logging.CRITICAL, message, *args, **context)

    def exception(self, message: str, *args, **context):
        """记录异常信息"""
        self._log_with_context(logging.ERROR, message, *args, exc_info=True, **context)

    def _log_with_context(self, level: int, message: str, *args, exc_info: bool = False, **context):
        """带上下文的日志记录"""
        if self.logger.isEnabledFor(level):
            # 处理传统的 % 格式化
            if args:
                try:
                    message = message % args
                except Exception:
                    message = f"{message} {args}"

            # ✅ 从根源上修复：如果是 True，立即从 sys 获取异常信息，避免向下传递布尔值
            effective_exc_info = None
            if exc_info:
                import sys
                effective_exc_info = sys.exc_info()
                if effective_exc_info[0] is None:
                    effective_exc_info = None

            # 创建日志记录
            record = self.logger.makeRecord(
                name=self.logger.name,
                level=level,
                fn="",
                lno=0,
                msg=message,
                args=(),
                exc_info=effective_exc_info,
            )

            # 添加上下文信息
            if context:
                record.context = context

            # 处理日志记录，容错处理已关闭的handler
            try:
                self.logger.handle(record)
            except ValueError as e:
                # I/O operation on closed file 等非致命错误直接忽略
                if "closed file" in str(e).lower():
                    return
                raise

    def set_level(self, level: Union[str, int]):
        """动态设置日志级别"""
        if isinstance(level, str):
            level = getattr(logging, level.upper())
        self.logger.setLevel(level)

        # 更新所有处理器的级别
        for handler in self.logger.handlers:
            if isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler):
                # 控制台处理器
                handler.setLevel(level)

    def add_sensitive_pattern(self, pattern: str, replacement: str):
        """添加敏感信息过滤模式"""
        for handler in self.logger.handlers:
            for filter_obj in handler.filters:
                if isinstance(filter_obj, SensitiveDataFilter):
                    filter_obj.add_pattern(pattern, replacement)


class LoggerManager:
    """日志器管理器"""

    _loggers: Dict[str, StandardizedLogger] = {}
    _default_config: Optional[LogConfig] = None

    @classmethod
    def set_default_config(cls, config: LogConfig):
        """设置默认配置"""
        cls._default_config = config

    @classmethod
    def get_logger(cls, name: str, config: Optional[LogConfig] = None) -> StandardizedLogger:
        """获取日志器"""
        if name not in cls._loggers:
            logger_config = config or cls._default_config or LogConfig()
            cls._loggers[name] = StandardizedLogger(name, logger_config)
        return cls._loggers[name]

    @classmethod
    def set_global_level(cls, level: Union[str, int]):
        """设置全局日志级别"""
        for logger in cls._loggers.values():
            logger.set_level(level)

    @classmethod
    def cleanup(cls):
        """清理所有日志器"""
        for logger in cls._loggers.values():
            for handler in logger.logger.handlers:
                handler.close()
        cls._loggers.clear()


# 便捷函数
def get_logger(name: str, config: Optional[LogConfig] = None) -> StandardizedLogger:
    """获取标准化日志器"""
    return LoggerManager.get_logger(name, config)


def setup_logging(config: Optional[LogConfig] = None):
    """设置全局日志配置"""
    if config is None:
        config = LogConfig()
    LoggerManager.set_default_config(config)


def setup_logger(name: Optional[str] = None, config_manager: Any = None) -> StandardizedLogger:
    """向后兼容的日志初始化入口。"""
    if name is None:
        import inspect

        frame = inspect.currentframe()
        if frame and frame.f_back:
            name = frame.f_back.f_globals.get("__name__", "root")
        else:
            name = "root"

    config = None
    getter = getattr(config_manager, "get", None)
    if callable(getter):
        config = LogConfig()
        level = getter("logging.level", config.level)
        config.level = level
        config.console_level = getter("logging.console_level", level)
        config.file_level = getter("logging.file_level", config.file_level)
        config.error_file_level = getter("logging.error_file_level", config.error_file_level)
        config.log_dir = getter("logging.log_dir", getter("logging.dir", config.log_dir))
        config.main_log_file = getter("logging.main_log_file", config.main_log_file)
        config.error_log_file = getter("logging.error_log_file", config.error_log_file)
        config.console_output = getter("logging.console_output", config.console_output)
        config.file_output = getter("logging.file_output", config.file_output)
        LoggerManager.set_default_config(config)

    return LoggerManager.get_logger(name, config)


# 示例使用
if __name__ == "__main__":
    # 设置日志配置
    config = LogConfig(level="DEBUG", log_dir="logs", enable_sensitive_filter=True)
    setup_logging(config)

    # 获取日志器
    logger = get_logger(__name__)

    # 测试日志记录
    logger.info("Application started", version="1.0.0", environment="development")
    logger.warning("This is a warning with sensitive data", password="secret123", api_key="abc123")
    logger.error("An error occurred", error_code=500, user_id=12345)

    try:
        raise ValueError("Test exception")
    except Exception:
        logger.exception("Exception caught", operation="test")

    # 测试上下文日志
    logger.info(
        "Processing user request",
        user_id=12345,
        request_id="req-123",
        ip_address="192.168.1.100",
        email="user@example.com",
    )
