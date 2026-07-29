from __future__ import annotations

from dataclasses import dataclass, field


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


_LegacyModelABExperimentRecord = ModelABExperimentRecord

__all__ = ["ModelABExperimentRecord", "_LegacyModelABExperimentRecord"]
