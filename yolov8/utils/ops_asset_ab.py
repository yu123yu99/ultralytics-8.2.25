from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from yolov8.utils.model_artifacts import UnifiedModelRecord
from yolov8.utils.ops_operator import resolve_ops_operator
import yolov8.utils.ops_feature_hub as _hub

publish_model_gray_release = _hub.publish_model_gray_release

@dataclass
class ModelABExperimentRecord:
    experiment_id: str
    created_at: str
    baseline_model_path: str
    baseline_model_name: str
    candidate_model_path: str
    candidate_model_name: str
    site_name: str = ""
    camera_name: str = ""
    traffic_ratio: int = 50
    task_type: str = ""
    dataset_path: str = ""
    primary_metric_label: str = "mAP50"
    baseline_primary_metric: float = -1.0
    candidate_primary_metric: float = -1.0
    baseline_map50: float = -1.0
    candidate_map50: float = -1.0
    baseline_precision: float = -1.0
    candidate_precision: float = -1.0
    baseline_recall: float = -1.0
    candidate_recall: float = -1.0
    baseline_validation_count: int = 0
    candidate_validation_count: int = 0
    recommendation: str = ""
    summary: str = ""
    suggestions: list[str] = field(default_factory=list)
    applied_as_default: bool = False
    report_path: str = ""
    json_path: str = ""
    baseline_online_fps: float = -1.0
    candidate_online_fps: float = -1.0
    baseline_online_alert_rate: float = -1.0
    candidate_online_alert_rate: float = -1.0
    baseline_online_hit_rate: float = -1.0
    candidate_online_hit_rate: float = -1.0
    last_metrics_at: str = ""
    stop_loss_alert_increase_pct: float = 20.0
    stop_loss_fps_drop_pct: float = 15.0
    stop_loss_hit_rate_drop_pct: float = 10.0
    runtime_status: str = "待采集线上指标"
    stop_loss_triggered: bool = False
    stop_loss_reason: str = ""
    promote_ready: bool = False
    promoted_release_id: str = ""
    promoted_at: str = ""

from yolov8.utils.ops_asset_ab_create import (
    _create_model_ab_experiment_legacy,
    create_model_ab_experiment as _create_model_ab_experiment,
)
from yolov8.utils.ops_asset_ab_records import _LegacyModelABExperimentRecord
from yolov8.utils.ops_asset_ab_runtime import (
    evaluate_model_ab_experiment as _evaluate_model_ab_experiment,
    list_model_ab_experiments as _list_model_ab_experiments,
    mark_model_ab_experiment_applied as _mark_model_ab_experiment_applied,
    promote_model_ab_experiment as _promote_model_ab_experiment,
    update_model_ab_runtime_metrics as _update_model_ab_runtime_metrics,
)
from yolov8.utils.ops_asset_ab_store import (
    _ab_index_path,
    _ab_scope_text,
    _coerce_ab_record,
    _dataset_path,
    _find_ab_record,
    _format_primary_metric,
    _load_ab_rows,
    _match_model_record,
    _metric_value,
    _persist_ab_record,
    _primary_metric_snapshot,
    _safe_pct_drop,
    _safe_pct_increase,
    _validation_count,
)


def create_model_ab_experiment(
    candidate_model_path: str,
    *,
    baseline_model_path: str = "",
    site_name: str = "",
    camera_name: str = "",
    traffic_ratio: int = 50,
    task_type: str = "",
    dataset_path: str = "",
    records: list[UnifiedModelRecord] | None = None,
    project_root: str | Path | None = None,
) -> ModelABExperimentRecord:
    return _create_model_ab_experiment(
        candidate_model_path,
        baseline_model_path=baseline_model_path,
        site_name=site_name,
        camera_name=camera_name,
        traffic_ratio=traffic_ratio,
        task_type=task_type,
        dataset_path=dataset_path,
        records=records,
        project_root=project_root,
    )


def list_model_ab_experiments(
    *,
    project_root: str | Path | None = None,
    model_path: str = "",
    limit: int | None = None,
) -> list[ModelABExperimentRecord]:
    return _list_model_ab_experiments(
        project_root=project_root,
        model_path=model_path,
        limit=limit,
    )


def mark_model_ab_experiment_applied(
    experiment_id: str,
    *,
    project_root: str | Path | None = None,
) -> ModelABExperimentRecord:
    return _mark_model_ab_experiment_applied(experiment_id, project_root=project_root)


def update_model_ab_runtime_metrics(
    experiment_id: str,
    *,
    baseline_fps: float,
    candidate_fps: float,
    baseline_alert_rate: float,
    candidate_alert_rate: float,
    baseline_hit_rate: float,
    candidate_hit_rate: float,
    stop_loss_alert_increase_pct: float | None = None,
    stop_loss_fps_drop_pct: float | None = None,
    stop_loss_hit_rate_drop_pct: float | None = None,
    project_root: str | Path | None = None,
) -> ModelABExperimentRecord:
    return _update_model_ab_runtime_metrics(
        experiment_id,
        baseline_fps=baseline_fps,
        candidate_fps=candidate_fps,
        baseline_alert_rate=baseline_alert_rate,
        candidate_alert_rate=candidate_alert_rate,
        baseline_hit_rate=baseline_hit_rate,
        candidate_hit_rate=candidate_hit_rate,
        stop_loss_alert_increase_pct=stop_loss_alert_increase_pct,
        stop_loss_fps_drop_pct=stop_loss_fps_drop_pct,
        stop_loss_hit_rate_drop_pct=stop_loss_hit_rate_drop_pct,
        project_root=project_root,
    )


def evaluate_model_ab_experiment(
    experiment_id: str,
    *,
    project_root: str | Path | None = None,
) -> ModelABExperimentRecord:
    return _evaluate_model_ab_experiment(experiment_id, project_root=project_root)


def promote_model_ab_experiment(
    experiment_id: str,
    *,
    config=None,
    approved_by: str = "",
    note: str = "",
    operator: str | None = None,
    project_root: str | Path | None = None,
) -> ModelABExperimentRecord:
    return _promote_model_ab_experiment(
        experiment_id,
        config=config,
        approved_by=approved_by,
        note=note,
        operator=resolve_ops_operator(operator),
        project_root=project_root,
    )


__all__ = [
    "ModelABExperimentRecord",
    "create_model_ab_experiment",
    "evaluate_model_ab_experiment",
    "list_model_ab_experiments",
    "mark_model_ab_experiment_applied",
    "promote_model_ab_experiment",
    "update_model_ab_runtime_metrics",
]
