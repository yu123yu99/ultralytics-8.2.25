"""Background worker for field-acceptance bundle exports."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QThread, Signal

from yolov8.utils.ops_feature_hub_records_core import AcceptanceReportExportBundle


class AcceptanceBundleExportThread(QThread):
    progress_changed = Signal(int, str)
    completed = Signal(object)
    failed = Signal(object)
    cancelled = Signal()

    def __init__(
        self,
        report_ids: list[str] | tuple[str, ...],
        *,
        project_root: str | Path | None,
        exporter: Callable[..., AcceptanceReportExportBundle],
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._report_ids = tuple(report_ids)
        self._project_root = project_root
        self._exporter = exporter

    def cancel(self) -> None:
        self.requestInterruption()

    def run(self) -> None:
        try:
            result = self._exporter(
                self._report_ids,
                project_root=self._project_root,
                should_cancel=self.isInterruptionRequested,
                progress=self.progress_changed.emit,
            )
        except InterruptedError:
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit(exc)
        else:
            self.completed.emit(result)


__all__ = ["AcceptanceBundleExportThread"]
