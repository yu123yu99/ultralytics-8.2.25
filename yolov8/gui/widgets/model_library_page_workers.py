"""Background workers for the model library page."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QThread, Signal

from yolov8.utils.model_artifacts import archive_historical_training_models
from yolov8.utils.yolo_ecosystem_capability_smoke import run_all_ecosystem_capability_smokes

LOGGER = logging.getLogger(__name__)


class ArchiveHistoricalModelsThread(QThread):
    """Import historical training models from the runs directory in the background."""

    archive_done = Signal(object)
    archive_failed = Signal(str)

    def __init__(
        self,
        project_root: Path | None,
        parent=None,
        *,
        archive_func: Callable = archive_historical_training_models,
    ) -> None:
        super().__init__(parent)
        self._project_root = project_root
        self._archive_func = archive_func

    def run(self) -> None:
        try:
            result = self._archive_func(project_root=self._project_root)
        except Exception as exc:
            LOGGER.exception("Failed to import historical training models into the model library.")
            self.archive_failed.emit(str(exc))
            return
        self.archive_done.emit(result)


class EcosystemCapabilitySmokeThread(QThread):
    """Run external YOLO ecosystem smoke checks without blocking the model library page."""

    smoke_done = Signal(object)
    smoke_failed = Signal(str)

    def __init__(
        self,
        project_root: Path | None,
        parent=None,
        *,
        smoke_func: Callable = run_all_ecosystem_capability_smokes,
    ) -> None:
        super().__init__(parent)
        self._project_root = project_root
        self._smoke_func = smoke_func

    def run(self) -> None:
        try:
            results = self._smoke_func(project_root=self._project_root)
        except Exception as exc:
            LOGGER.exception("External ecosystem capability smoke check failed.")
            self.smoke_failed.emit(str(exc))
            return
        self.smoke_done.emit(results)
