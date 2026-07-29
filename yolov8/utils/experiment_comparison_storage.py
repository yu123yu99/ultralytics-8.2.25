"""Storage adapters for canonical and legacy experiment layouts."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Optional

from yolov8.utils.experiment_comparison_config import ExperimentComparisonSettings
from yolov8.utils.experiment_comparison_models import ExperimentResult


class ExperimentResultLoader:
    """Load experiment results from the manager repository and legacy folders."""

    def __init__(
        self,
        settings: ExperimentComparisonSettings,
        logger: logging.Logger,
    ) -> None:
        self.settings = settings
        self.logger = logger

    def load(
        self,
        root: Path,
        experiment_ids: Optional[Sequence[str]],
    ) -> list[ExperimentResult]:
        requested = self._requested_ids(experiment_ids)
        if requested == ():
            return []
        if not root.exists():
            self.logger.warning("Experiment directory does not exist: %s", root)
            return []
        if not root.is_dir():
            self.logger.warning("Experiment path is not a directory: %s", root)
            return []

        requested_set = set(requested) if requested is not None else None
        loaded: dict[str, ExperimentResult] = {}
        self._load_repository(root, requested_set, loaded)
        for directory in self._experiment_directories(root):
            if not directory.is_dir():
                continue
            experiment_id = directory.name
            if experiment_id in loaded or (
                requested_set is not None and experiment_id not in requested_set
            ):
                continue
            metadata_path = directory / self.settings.legacy_metadata_filename
            if not metadata_path.is_file():
                continue
            try:
                loaded[experiment_id] = self._legacy_record(
                    root,
                    directory,
                    metadata_path,
                )
            except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
                self.logger.warning(
                    "Ignoring invalid experiment %s: %s",
                    experiment_id,
                    exc,
                )

        if requested is not None:
            return [loaded[experiment_id] for experiment_id in requested if experiment_id in loaded]
        return sorted(
            loaded.values(),
            key=lambda experiment: (experiment.timestamp, experiment.experiment_id),
        )

    def _load_repository(
        self,
        root: Path,
        requested: Optional[set[str]],
        loaded: dict[str, ExperimentResult],
    ) -> None:
        path = root / self.settings.repository_filename
        if not path.is_file():
            return
        try:
            payload = self._json_object(path)
            records = payload.get("experiments")
            if not isinstance(records, list):
                raise ValueError("repository experiments must be a list")
        except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
            self.logger.warning("Ignoring invalid experiment repository %s: %s", path, exc)
            return

        for index, record in enumerate(records):
            try:
                experiment = self._repository_record(root, record)
                if requested is not None and experiment.experiment_id not in requested:
                    continue
                if experiment.experiment_id in loaded:
                    raise ValueError("duplicate experiment_id")
                loaded[experiment.experiment_id] = experiment
            except (OSError, TypeError, ValueError) as exc:
                self.logger.warning(
                    "Ignoring invalid repository experiment %d: %s",
                    index,
                    exc,
                )

    def _repository_record(self, root: Path, record: Any) -> ExperimentResult:
        if not isinstance(record, Mapping):
            raise TypeError("repository experiment must be an object")
        experiment_id = record.get("experiment_id")
        artifact_dir = self._artifact_directory(root, record.get("artifact_dir"))
        model_path = self._model_path(
            record.get("model_path"),
            [artifact_dir] if artifact_dir is not None else [],
        )
        return ExperimentResult(
            experiment_id=experiment_id,
            experiment_name=record.get("name", experiment_id),
            config=record.get("hyperparameters", {}),
            metrics=record.get("metrics", {}),
            training_time=record.get("training_time", 0),
            timestamp=record.get("updated_at") or record.get("created_at") or "",
            model_path=model_path,
        )

    def _legacy_record(
        self,
        root: Path,
        directory: Path,
        metadata_path: Path,
    ) -> ExperimentResult:
        metadata = self._json_object(metadata_path)
        results_path = directory / self.settings.legacy_results_filename
        results = self._json_object(results_path) if results_path.is_file() else {}
        metrics = results.get("metrics", metadata.get("metrics", {}))
        model_path = self._model_path(
            metadata.get("model_path"),
            [directory],
        )
        return ExperimentResult(
            experiment_id=directory.name,
            experiment_name=metadata.get("name", directory.name),
            config=metadata.get("config", metadata.get("hyperparameters", {})),
            metrics=metrics,
            training_time=metadata.get(
                "training_time",
                results.get("training_time", 0),
            ),
            timestamp=metadata.get("timestamp")
            or metadata.get("updated_at")
            or metadata.get("created_at")
            or "",
            model_path=model_path,
        )

    def _model_path(
        self,
        configured: Any,
        search_roots: Sequence[Optional[Path]],
    ) -> Optional[str]:
        if configured is not None:
            if not isinstance(configured, (str, Path)) or not str(configured).strip():
                raise ValueError("model_path must be a non-empty path")
            return str(Path(configured).expanduser())
        for root in search_roots:
            if root is None or not root.is_dir():
                continue
            for pattern in self.settings.model_patterns:
                candidates = sorted(
                    (path for path in root.glob(pattern) if path.is_file()),
                    key=lambda path: path.as_posix(),
                )
                if candidates:
                    return str(candidates[0])
        return None

    @staticmethod
    def _artifact_directory(root: Path, value: Any) -> Optional[Path]:
        if value in (None, ""):
            return None
        if not isinstance(value, (str, Path)):
            raise TypeError("artifact_dir must be a path")
        path = Path(value).expanduser()
        candidates = [path.resolve()] if path.is_absolute() else [
            (root / path).resolve(),
            path.resolve(),
        ]
        resolved_root = root.resolve()
        for candidate in candidates:
            try:
                candidate.relative_to(resolved_root)
            except ValueError:
                continue
            if candidate.is_dir():
                return candidate
        return None

    def _experiment_directories(self, root: Path) -> list[Path]:
        try:
            return sorted(root.iterdir(), key=lambda path: path.name)
        except OSError as exc:
            self.logger.warning("Unable to enumerate experiment directory %s: %s", root, exc)
            return []

    @staticmethod
    def _json_object(path: Path) -> dict[str, Any]:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(payload, dict):
            raise TypeError(f"JSON root must be an object: {path}")
        return payload

    @staticmethod
    def _requested_ids(
        values: Optional[Sequence[str]],
    ) -> Optional[tuple[str, ...]]:
        if values is None:
            return None
        if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
            raise TypeError("experiment_ids must be a sequence of strings")
        normalized: list[str] = []
        for value in values:
            if not isinstance(value, str) or not value.strip():
                raise ValueError("experiment_ids must contain non-empty strings")
            candidate = value.strip()
            if candidate not in normalized:
                normalized.append(candidate)
        return tuple(normalized)


__all__ = ["ExperimentResultLoader"]
