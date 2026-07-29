#!/usr/bin/env python3
"""Concurrent, durable experiment metadata management."""

from __future__ import annotations

import copy
import csv
import io
import json
import logging
import math
import shutil
import threading
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from numbers import Real
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

from yolov8.utils.common.file import atomic_write

logger = logging.getLogger(__name__)

_SCHEMA_VERSION = 1
_VALID_STATUSES = frozenset({"running", "completed", "failed", "cancelled"})
_LOCKS_GUARD = threading.Lock()
_REPOSITORY_LOCKS: dict[Path, threading.RLock] = {}


def _repository_lock(path: Path) -> threading.RLock:
    resolved = path.expanduser().resolve()
    with _LOCKS_GUARD:
        return _REPOSITORY_LOCKS.setdefault(resolved, threading.RLock())


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _default_experiments_dir() -> str:
    from yolov8.utils.config import get_config

    value = get_config().get("experiments.manager_dir", None)
    if value in (None, ""):
        raise KeyError("Missing required configuration: experiments.manager_dir")
    return str(value)


@dataclass
class Experiment:
    """Serializable experiment record."""

    experiment_id: str
    name: str
    description: str
    created_at: str
    status: str
    hyperparameters: Dict[str, Any]
    metrics: Dict[str, float]
    model_path: Optional[str] = None
    config_path: Optional[str] = None
    notes: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    artifact_dir: Optional[str] = None
    updated_at: Optional[str] = None


class ExperimentManager:
    """Manage experiment records in one atomic JSON repository."""

    def __init__(
        self,
        experiments_dir: Optional[str] = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.logger = logger or logging.getLogger(__name__)
        resolved_dir = experiments_dir if experiments_dir is not None else _default_experiments_dir()
        if not str(resolved_dir).strip():
            raise ValueError("experiments_dir is required")
        self.experiments_dir = Path(resolved_dir).expanduser().resolve()
        self.experiments_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_file = self.experiments_dir / "experiments_metadata.json"
        self.artifacts_dir = self.experiments_dir / "artifacts"
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self._lock = _repository_lock(self.metadata_file)
        self.experiments: Dict[str, Experiment] = {}
        self._metadata_needs_repair = False
        self._session_created = 0
        self._session_completed = 0
        self._session_failed = 0
        self._load_metadata()

    def _load_metadata(self) -> None:
        with self._lock:
            self._load_metadata_locked()

    def _load_metadata_locked(self) -> None:
        if not self.metadata_file.is_file():
            self.experiments = {}
            self._metadata_needs_repair = False
            return

        needs_repair = False
        loaded: Dict[str, Experiment] = {}
        try:
            payload = json.loads(self.metadata_file.read_text(encoding="utf-8-sig"))
            if not isinstance(payload, dict):
                raise ValueError("metadata root must be an object")
            records = payload.get("experiments", [])
            if not isinstance(records, list):
                raise ValueError("metadata experiments must be a list")
            for index, raw_record in enumerate(records):
                try:
                    experiment = self._experiment_from_record(raw_record)
                    if experiment.experiment_id in loaded:
                        raise ValueError("duplicate experiment_id")
                    loaded[experiment.experiment_id] = experiment
                except (TypeError, ValueError) as exc:
                    needs_repair = True
                    self.logger.warning(
                        "Ignoring invalid experiment record %d: %s",
                        index,
                        exc,
                    )
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            needs_repair = True
            self.logger.warning("Unable to load experiment metadata: %s", exc)

        self.experiments = loaded
        self._metadata_needs_repair = needs_repair
        self.logger.info("Loaded %d experiment records", len(loaded))

    @staticmethod
    def _experiment_from_record(raw_record: Any) -> Experiment:
        if not isinstance(raw_record, dict):
            raise ValueError("experiment record must be an object")
        allowed = {item.name for item in fields(Experiment)}
        data = {key: value for key, value in raw_record.items() if key in allowed}
        experiment = Experiment(**data)
        ExperimentManager._validate_experiment(experiment)
        experiment.hyperparameters = copy.deepcopy(experiment.hyperparameters)
        experiment.metrics = dict(experiment.metrics)
        experiment.tags = list(experiment.tags)
        return experiment

    @staticmethod
    def _validate_experiment(experiment: Experiment) -> None:
        if (
            not isinstance(experiment.experiment_id, str)
            or not experiment.experiment_id.strip()
            or not isinstance(experiment.name, str)
            or not experiment.name.strip()
        ):
            raise ValueError("experiment id and name are required")
        if experiment.status not in _VALID_STATUSES:
            raise ValueError(f"invalid experiment status: {experiment.status}")
        if not isinstance(experiment.hyperparameters, dict):
            raise ValueError("hyperparameters must be an object")
        if not isinstance(experiment.metrics, dict):
            raise ValueError("metrics must be an object")
        experiment.metrics = ExperimentManager._normalize_metrics(experiment.metrics)
        experiment.tags = ExperimentManager._normalize_tags(experiment.tags)
        datetime.fromisoformat(experiment.created_at.replace("Z", "+00:00"))

    @staticmethod
    def _normalize_metrics(metrics: Dict[str, float]) -> Dict[str, float]:
        if not isinstance(metrics, dict):
            raise TypeError("metrics must be a mapping")
        normalized: Dict[str, float] = {}
        for name, value in metrics.items():
            metric_name = str(name).strip()
            if not metric_name:
                raise ValueError("metric names cannot be empty")
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"metric {metric_name} must be numeric")
            numeric = float(value)
            if not math.isfinite(numeric):
                raise ValueError(f"metric {metric_name} must be finite")
            normalized[metric_name] = numeric
        return normalized

    @staticmethod
    def _normalize_tags(tags: Optional[List[str]]) -> List[str]:
        if tags is None:
            return []
        if not isinstance(tags, list):
            raise TypeError("tags must be a list")
        normalized = []
        for tag in tags:
            value = str(tag).strip()
            if value and value not in normalized:
                normalized.append(value)
        return normalized

    def _refresh_for_write_locked(self) -> None:
        self._load_metadata_locked()
        if self._metadata_needs_repair and self.metadata_file.is_file():
            quarantine = self.metadata_file.with_name(
                f"{self.metadata_file.stem}.corrupt-{uuid4().hex}{self.metadata_file.suffix}"
            )
            shutil.copy2(self.metadata_file, quarantine)
            self.logger.warning("Preserved invalid metadata at %s", quarantine)

    def _save_metadata(self) -> None:
        with self._lock:
            self._save_metadata_locked()

    def _save_metadata_locked(self) -> None:
        payload = {
            "schema_version": _SCHEMA_VERSION,
            "last_updated": _utc_now().isoformat(),
            "experiments": [
                asdict(experiment)
                for experiment in sorted(
                    self.experiments.values(),
                    key=lambda item: item.experiment_id,
                )
            ],
        }
        content = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False)
        if not atomic_write(self.metadata_file, content + "\n", encoding="utf-8"):
            raise OSError(f"Unable to atomically write experiment metadata: {self.metadata_file}")
        self._metadata_needs_repair = False

    def create_experiment(
        self,
        name: str,
        description: str = "",
        hyperparameters: Optional[Dict[str, Any]] = None,
        tags: Optional[List[str]] = None,
    ) -> str:
        normalized_name = str(name).strip()
        if not normalized_name:
            raise ValueError("experiment name is required")
        if hyperparameters is not None and not isinstance(hyperparameters, dict):
            raise TypeError("hyperparameters must be a mapping")
        normalized_tags = self._normalize_tags(tags)

        with self._lock:
            self._refresh_for_write_locked()
            now = _utc_now()
            experiment_id = f"{now:%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}"
            artifact_dir = self.artifacts_dir / experiment_id
            artifact_dir.mkdir(parents=True, exist_ok=False)
            experiment = Experiment(
                experiment_id=experiment_id,
                name=normalized_name,
                description=str(description),
                created_at=now.isoformat(),
                updated_at=now.isoformat(),
                status="running",
                hyperparameters=copy.deepcopy(hyperparameters or {}),
                metrics={},
                tags=normalized_tags,
                artifact_dir=str(artifact_dir),
            )
            self.experiments[experiment_id] = experiment
            try:
                self._save_metadata_locked()
            except Exception:
                self.experiments.pop(experiment_id, None)
                shutil.rmtree(artifact_dir, ignore_errors=True)
                raise
            self._session_created += 1
        self.logger.info("Created experiment %s (%s)", normalized_name, experiment_id)
        return experiment_id

    def update_experiment(
        self,
        experiment_id: str,
        metrics: Optional[Dict[str, float]] = None,
        status: Optional[str] = None,
        model_path: Optional[str] = None,
        notes: Optional[str] = None,
        config_path: Optional[str] = None,
    ) -> bool:
        normalized_metrics = self._normalize_metrics(metrics) if metrics is not None else None
        if status is not None and status not in _VALID_STATUSES:
            raise ValueError(f"invalid experiment status: {status}")

        with self._lock:
            self._refresh_for_write_locked()
            experiment = self.experiments.get(experiment_id)
            if experiment is None:
                self.logger.warning("Experiment does not exist: %s", experiment_id)
                return False

            previous = copy.deepcopy(experiment)
            if normalized_metrics is not None:
                experiment.metrics.update(normalized_metrics)
            if status is not None:
                experiment.status = status
            if model_path is not None:
                experiment.model_path = str(model_path)
            if config_path is not None:
                experiment.config_path = str(config_path)
            if notes is not None:
                experiment.notes = str(notes)
            experiment.updated_at = _utc_now().isoformat()
            try:
                self._save_metadata_locked()
            except Exception:
                self.experiments[experiment_id] = previous
                raise

            if status != previous.status:
                if status == "completed":
                    self._session_completed += 1
                elif status == "failed":
                    self._session_failed += 1
        return True

    def complete_experiment(
        self,
        experiment_id: str,
        metrics: Optional[Dict[str, float]] = None,
        model_path: Optional[str] = None,
    ) -> bool:
        return self.update_experiment(
            experiment_id,
            metrics=metrics,
            status="completed",
            model_path=model_path,
        )

    def fail_experiment(self, experiment_id: str, notes: Optional[str] = None) -> bool:
        return self.update_experiment(experiment_id, status="failed", notes=notes)

    def get_experiment(self, experiment_id: str) -> Optional[Experiment]:
        with self._lock:
            self._load_metadata_locked()
            experiment = self.experiments.get(experiment_id)
            return copy.deepcopy(experiment) if experiment is not None else None

    def list_experiments(
        self,
        status: Optional[str] = None,
        tags: Optional[List[str]] = None,
    ) -> List[Experiment]:
        if status is not None and status not in _VALID_STATUSES:
            raise ValueError(f"invalid experiment status: {status}")
        normalized_tags = self._normalize_tags(tags)
        with self._lock:
            self._load_metadata_locked()
            experiments = list(self.experiments.values())
            if status is not None:
                experiments = [item for item in experiments if item.status == status]
            if normalized_tags:
                experiments = [
                    item
                    for item in experiments
                    if any(tag in item.tags for tag in normalized_tags)
                ]
            experiments.sort(key=lambda item: item.created_at, reverse=True)
            return copy.deepcopy(experiments)

    def compare_experiments(
        self,
        experiment_ids: List[str],
        metrics: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            self._load_metadata_locked()
            experiments = [
                self.experiments[experiment_id]
                for experiment_id in experiment_ids
                if experiment_id in self.experiments
            ]
            if not experiments:
                return {}
            metric_names = (
                sorted({name for experiment in experiments for name in experiment.metrics})
                if metrics is None
                else list(dict.fromkeys(str(name) for name in metrics))
            )
            comparison = {
                "experiments": [asdict(experiment) for experiment in experiments],
                "metrics_comparison": {},
            }
            for metric_name in metric_names:
                values = [experiment.metrics.get(metric_name) for experiment in experiments]
                available = [value for value in values if value is not None]
                comparison["metrics_comparison"][metric_name] = {
                    "values": values,
                    "best": max(available) if available else None,
                    "worst": min(available) if available else None,
                    "average": (
                        sum(available) / len(available) if available else None
                    ),
                }
            return comparison

    def get_best_experiment(
        self,
        metric: str,
        mode: str = "max",
        status: Optional[str] = "completed",
    ) -> Optional[Experiment]:
        metric_name = str(metric).strip()
        if not metric_name:
            raise ValueError("metric is required")
        normalized_mode = str(mode).strip().lower()
        if normalized_mode not in {"min", "max"}:
            raise ValueError("mode must be 'min' or 'max'")
        candidates = [
            experiment
            for experiment in self.list_experiments(status=status)
            if metric_name in experiment.metrics
        ]
        if not candidates:
            return None
        return copy.deepcopy(
            (max if normalized_mode == "max" else min)(
                candidates,
                key=lambda item: item.metrics[metric_name],
            )
        )

    def delete_experiment(
        self,
        experiment_id: str,
        *,
        delete_artifacts: bool = False,
    ) -> bool:
        with self._lock:
            self._refresh_for_write_locked()
            experiment = self.experiments.get(experiment_id)
            if experiment is None:
                return False
            artifact_path = None
            staged_deletion = None
            if delete_artifacts and experiment.artifact_dir:
                artifact_path = Path(experiment.artifact_dir).expanduser().resolve()
                if artifact_path.parent != self.artifacts_dir:
                    raise ValueError("experiment artifact directory is outside the repository")
                if artifact_path.exists():
                    staged_deletion = self.artifacts_dir / (
                        f".deleting-{experiment_id}-{uuid4().hex}"
                    )
                    artifact_path.replace(staged_deletion)
            self.experiments.pop(experiment_id)
            try:
                self._save_metadata_locked()
            except Exception:
                self.experiments[experiment_id] = experiment
                if staged_deletion is not None and artifact_path is not None:
                    staged_deletion.replace(artifact_path)
                raise
            if staged_deletion is not None:
                try:
                    shutil.rmtree(staged_deletion, ignore_errors=False)
                except OSError as exc:
                    self.logger.warning(
                        "Unable to remove deleted experiment artifacts %s: %s",
                        staged_deletion,
                        exc,
                    )
        return True

    def export_experiment_csv(self, output_path: str) -> Path:
        destination = Path(output_path).expanduser().resolve()
        with self._lock:
            self._load_metadata_locked()
            stream = io.StringIO(newline="")
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "Experiment ID",
                    "Name",
                    "Status",
                    "Created At",
                    "Metrics",
                    "Hyperparams",
                ]
            )
            for experiment in sorted(
                self.experiments.values(),
                key=lambda item: item.created_at,
            ):
                metrics_text = " | ".join(
                    f"{name}:{value:.4f}"
                    for name, value in sorted(experiment.metrics.items())
                )
                hyperparameters_text = " | ".join(
                    f"{name}:{value}"
                    for name, value in sorted(experiment.hyperparameters.items())
                )
                writer.writerow(
                    [
                        experiment.experiment_id,
                        experiment.name,
                        experiment.status,
                        experiment.created_at,
                        metrics_text,
                        hyperparameters_text,
                    ]
                )
            if not atomic_write(
                destination,
                "\ufeff" + stream.getvalue(),
                encoding="utf-8",
            ):
                raise OSError(f"Unable to atomically export experiments: {destination}")
        self.logger.info("Exported experiment report to %s", destination)
        return destination

    def get_statistics(self) -> Dict[str, Any]:
        with self._lock:
            self._load_metadata_locked()
            total = len(self.experiments)
            completed = sum(
                1 for experiment in self.experiments.values() if experiment.status == "completed"
            )
            failed = sum(
                1 for experiment in self.experiments.values() if experiment.status == "failed"
            )
            running = sum(
                1 for experiment in self.experiments.values() if experiment.status == "running"
            )
            cancelled = sum(
                1 for experiment in self.experiments.values() if experiment.status == "cancelled"
            )
            terminal = completed + failed
            return {
                "total_experiments": total,
                "completed_experiments": completed,
                "failed_experiments": failed,
                "running_experiments": running,
                "cancelled_experiments": cancelled,
                "success_rate": completed / terminal if terminal else 0.0,
                "session_created": self._session_created,
                "session_completed": self._session_completed,
                "session_failed": self._session_failed,
            }

    def reset_statistics(self) -> None:
        with self._lock:
            self._session_created = 0
            self._session_completed = 0
            self._session_failed = 0
        self.logger.info("Reset experiment manager session statistics")

    def __enter__(self) -> "ExperimentManager":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self.logger.info("Experiment manager closed")
        return False


def create_experiment_manager(
    experiments_dir: Optional[str] = None,
    logger: Optional[logging.Logger] = None,
) -> ExperimentManager:
    """Create an experiment manager."""
    return ExperimentManager(experiments_dir, logger)


__all__ = ["Experiment", "ExperimentManager", "create_experiment_manager"]
