"""Background worker for field-acceptance report lifecycle actions."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence

from PySide6.QtCore import QThread, Signal


def _supports_keyword(operation: Callable[..., object], name: str) -> bool:
    try:
        parameters = inspect.signature(operation).parameters.values()
    except (TypeError, ValueError):
        return True
    return any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD or parameter.name == name
        for parameter in parameters
    )


class AcceptanceReportLifecycleThread(QThread):
    progress_changed = Signal(int, str)
    completed = Signal(object)
    failed = Signal(object)
    cancelled = Signal()

    def __init__(
        self,
        operation: Callable[..., object],
        *,
        args: Sequence[object] = (),
        kwargs: Mapping[str, object] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._operation = operation
        self._args = tuple(args)
        self._kwargs = dict(kwargs or {})

    def cancel(self) -> None:
        self.requestInterruption()

    def run(self) -> None:
        kwargs = dict(self._kwargs)
        if _supports_keyword(self._operation, "should_cancel"):
            kwargs["should_cancel"] = self.isInterruptionRequested
        if _supports_keyword(self._operation, "progress"):
            kwargs["progress"] = self.progress_changed.emit
        try:
            result = self._operation(*self._args, **kwargs)
        except InterruptedError:
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit(exc)
        else:
            self.completed.emit(result)


__all__ = ["AcceptanceReportLifecycleThread"]
