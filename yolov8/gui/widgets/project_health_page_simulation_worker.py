"""Background worker for hardware-free acceptance on ProjectHealthPage."""

from __future__ import annotations

from threading import Event
from typing import Sequence

from PySide6.QtCore import QThread, Signal

from yolov8.simulation.acceptance import (
    AcceptanceExecutionSettings,
    CancellableAcceptanceExecutor,
    SimulationAcceptanceRunner,
)


_acceptance_executor_factory = CancellableAcceptanceExecutor


class _SimulationAcceptanceThread(QThread):
    """Run preflight or pytest acceptance without blocking the PySide6 event loop."""

    preflight_done = Signal(object)
    execution_done = Signal(object)
    execution_failed = Signal(str)

    def __init__(
        self,
        runner: SimulationAcceptanceRunner,
        settings: AcceptanceExecutionSettings,
        *,
        preflight_only: bool,
        suite_ids: Sequence[str] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._runner = runner
        self._settings = settings
        self._preflight_only = bool(preflight_only)
        self._suite_ids = tuple(suite_ids) if suite_ids else None
        self._stop_event = Event()

    def request_stop(self) -> None:
        self._stop_event.set()

    def _is_cancelled(self) -> bool:
        return self._stop_event.is_set() or self.isInterruptionRequested()

    def run(self) -> None:
        try:
            if self._preflight_only:
                results = self._runner.preflight(self._suite_ids)
                if not self._is_cancelled():
                    self.preflight_done.emit(results)
                return

            executor = _acceptance_executor_factory(self._runner, self._settings)
            result = executor.run(self._suite_ids, is_cancelled=self._is_cancelled)
            self.execution_done.emit(result)
        except Exception as exc:
            if not self.isInterruptionRequested():
                self.execution_failed.emit(str(exc))


__all__ = ["_SimulationAcceptanceThread"]
