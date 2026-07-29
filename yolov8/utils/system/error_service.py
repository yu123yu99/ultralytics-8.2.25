#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
统一错误服务模块 (Error Service)
项目官方推荐的错误处理入口，整合了诊断、自愈、日志及告警功能。
"""

from yolov8.utils.common.error_management import (
    ErrorCategory,
    ErrorStrategy,
    FriendlyError,
    UnifiedErrorHandler,
    EnhancedErrorHandler,
    safe_import,
    safe_call,
    error_handler,
)

# 以下是为测试与上层兼容性提供的轻量实现
import inspect
from dataclasses import dataclass, field
from typing import Callable, Any, Optional

try:
    from yolov8.utils.crash_recovery import (
        CrashRecoveryManager as _BaseCrashRecoveryManager,
    )
except Exception:  # pragma: no cover
    _BaseCrashRecoveryManager = None


@dataclass
class RecoveryResult:
    success: bool = False
    retry_count: int = 0
    final_error: Optional[Exception] = None
    result: Any = None


@dataclass
class ErrorContext:
    operation: str = ""
    component: str = ""
    error: Optional[Exception] = None
    retry_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RecoveryAction:
    name: str = "noop"
    handler: Optional[Callable[..., Any]] = None
    description: str = ""
    max_retries: int = 1

    def run(self, context: Optional[ErrorContext] = None) -> Any:
        if self.handler is None:
            return None
        try:
            signature = inspect.signature(self.handler)
            if len(signature.parameters) == 0:
                return self.handler()
        except (TypeError, ValueError):
            pass
        return self.handler(context)


@dataclass
class DiagnosticIssue:
    name: str = ""
    severity: str = "warning"
    detail: str = ""
    suggestion: str = ""


class DiagnosticTool:
    """Collect lightweight diagnostic issues for legacy imports."""

    def __init__(self) -> None:
        self.issues: list[DiagnosticIssue] = []

    def add_issue(
        self,
        name: str,
        *,
        severity: str = "warning",
        detail: str = "",
        suggestion: str = "",
    ) -> DiagnosticIssue:
        issue = DiagnosticIssue(
            name=name,
            severity=severity,
            detail=detail,
            suggestion=suggestion,
        )
        self.issues.append(issue)
        return issue

    def has_issues(self, severity: Optional[str] = None) -> bool:
        if severity is None:
            return bool(self.issues)
        return any(issue.severity == severity for issue in self.issues)

    def run_basic_checks(self) -> list[DiagnosticIssue]:
        return list(self.issues)

    def summary(self) -> dict[str, Any]:
        return {
            "total": len(self.issues),
            "by_severity": {
                severity: sum(1 for issue in self.issues if issue.severity == severity)
                for severity in {issue.severity for issue in self.issues}
            },
        }


class EnhancedAutoRecovery:
    def __init__(
        self,
        logger=None,
        *,
        max_retries: int = 0,
        recovery_actions: Optional[list[RecoveryAction]] = None,
    ):
        self.logger = logger
        self.max_retries = max(0, int(max_retries))
        self.recovery_actions = list(recovery_actions or [])

    def handle_with_auto_recovery(
        self, func: Callable, *args: Any, **kwargs: Any
    ) -> RecoveryResult:
        final_error: Optional[Exception] = None
        operation = getattr(func, "__name__", "")
        for attempt in range(self.max_retries + 1):
            try:
                result = func(*args, **kwargs)
                return RecoveryResult(success=True, retry_count=attempt, result=result)
            except Exception as exc:
                final_error = exc
                if self.logger:
                    self.logger.warning(
                        "auto recovery attempt %s failed: %s", attempt + 1, exc
                    )
                if attempt >= self.max_retries:
                    break
                context = ErrorContext(
                    operation=operation,
                    error=exc,
                    retry_count=attempt + 1,
                )
                for action in self.recovery_actions:
                    try:
                        action.run(context)
                    except Exception as action_exc:
                        if self.logger:
                            self.logger.warning(
                                "recovery action %s failed: %s",
                                action.name,
                                action_exc,
                            )
        return RecoveryResult(
            success=False,
            retry_count=self.max_retries,
            final_error=final_error,
        )


class ModelNotFoundError(Exception):
    pass


class APIKeyMissingError(Exception):
    pass


if _BaseCrashRecoveryManager is not None:

    class CrashRecoveryManager(_BaseCrashRecoveryManager):
        def __init__(
            self,
            checkpoint_dir: str = "runs/train",
            training_pid_file: str = "runs/train/training.pid",
            logger_obj=None,
        ):
            super().__init__(
                checkpoint_dir=checkpoint_dir,
                training_pid_file=training_pid_file,
                logger_obj=logger_obj,
            )
else:  # pragma: no cover

    class CrashRecoveryManager:
        def __init__(self, *args: Any, **kwargs: Any):
            self.args = args
            self.kwargs = kwargs


default_auto_recovery = EnhancedAutoRecovery()

# 定义单例别名
error_svc = UnifiedErrorHandler()
diag_tool = DiagnosticTool()

__all__ = [
    "ErrorCategory",
    "ErrorContext",
    "ErrorStrategy",
    "RecoveryAction",
    "RecoveryResult",
    "FriendlyError",
    "ModelNotFoundError",
    "APIKeyMissingError",
    "UnifiedErrorHandler",
    "EnhancedErrorHandler",
    "DiagnosticTool",
    "DiagnosticIssue",
    "CrashRecoveryManager",
    "EnhancedAutoRecovery",
    "safe_import",
    "safe_call",
    "error_handler",
    "default_auto_recovery",
    "error_svc",
    "diag_tool",
]
