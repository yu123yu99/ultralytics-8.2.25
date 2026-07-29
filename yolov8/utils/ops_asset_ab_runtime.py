from __future__ import annotations

from pathlib import Path

from yolov8.utils.ops_asset_ab_records import ModelABExperimentRecord
from yolov8.utils.ops_asset_ab_store import (
    _coerce_ab_record,
    _find_ab_record,
    _load_ab_rows,
    _persist_ab_record,
    _safe_pct_drop,
    _safe_pct_increase,
)
import yolov8.utils.ops_feature_hub as _hub
from yolov8.utils.ops_operator import resolve_ops_operator


def _facade():
    from yolov8.utils import ops_asset_ab as facade

    return facade


def list_model_ab_experiments(
    *,
    project_root: str | Path | None = None,
    model_path: str = "",
    limit: int | None = None,
) -> list[ModelABExperimentRecord]:
    records = [_coerce_ab_record(item) for item in _load_ab_rows(project_root)]
    model_text = str(model_path or "").strip()
    if model_text:
        records = [
            item
            for item in records
            if model_text
            in {
                item.baseline_model_path,
                item.candidate_model_path,
                Path(item.candidate_model_path).name,
                Path(item.baseline_model_path).name,
            }
        ]
    records = sorted(records, key=lambda item: item.created_at, reverse=True)
    return records[:limit] if limit else records


def mark_model_ab_experiment_applied(
    experiment_id: str,
    *,
    project_root: str | Path | None = None,
) -> ModelABExperimentRecord:
    record = _find_ab_record(experiment_id, project_root=project_root)
    record.applied_as_default = True
    if record.runtime_status in {"待采集线上指标", "待补充线上指标"}:
        record.runtime_status = "已采纳待观察"
    return _persist_ab_record(record, project_root=project_root)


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
    record = _find_ab_record(experiment_id, project_root=project_root)
    record.baseline_online_fps = float(baseline_fps)
    record.candidate_online_fps = float(candidate_fps)
    record.baseline_online_alert_rate = float(baseline_alert_rate)
    record.candidate_online_alert_rate = float(candidate_alert_rate)
    record.baseline_online_hit_rate = float(baseline_hit_rate)
    record.candidate_online_hit_rate = float(candidate_hit_rate)
    record.last_metrics_at = _hub._now_text()
    if stop_loss_alert_increase_pct is not None:
        record.stop_loss_alert_increase_pct = max(
            float(stop_loss_alert_increase_pct), 0.0
        )
    if stop_loss_fps_drop_pct is not None:
        record.stop_loss_fps_drop_pct = max(float(stop_loss_fps_drop_pct), 0.0)
    if stop_loss_hit_rate_drop_pct is not None:
        record.stop_loss_hit_rate_drop_pct = max(
            float(stop_loss_hit_rate_drop_pct), 0.0
        )
    record.runtime_status = "已写入线上指标"
    return _persist_ab_record(record, project_root=project_root)


def evaluate_model_ab_experiment(
    experiment_id: str,
    *,
    project_root: str | Path | None = None,
) -> ModelABExperimentRecord:
    record = _find_ab_record(experiment_id, project_root=project_root)
    metrics_ready = (
        record.baseline_online_fps >= 0
        and record.candidate_online_fps >= 0
        and record.baseline_online_alert_rate >= 0
        and record.candidate_online_alert_rate >= 0
        and record.baseline_online_hit_rate >= 0
        and record.candidate_online_hit_rate >= 0
    )
    if not metrics_ready:
        record.runtime_status = "待补充线上指标"
        record.promote_ready = False
        record.stop_loss_triggered = False
        record.stop_loss_reason = ""
        record.summary = f"{record.summary.split('；')[0]}；当前还缺少线上指标，暂时无法判断是否止损或转正。"
        return _persist_ab_record(record, project_root=project_root)

    fps_drop_pct = _safe_pct_drop(
        record.baseline_online_fps, record.candidate_online_fps
    )
    alert_increase_pct = _safe_pct_increase(
        record.baseline_online_alert_rate, record.candidate_online_alert_rate
    )
    hit_rate_drop_pct = _safe_pct_drop(
        record.baseline_online_hit_rate, record.candidate_online_hit_rate
    )
    reasons: list[str] = []
    if alert_increase_pct is not None and alert_increase_pct > float(
        record.stop_loss_alert_increase_pct or 0.0
    ):
        reasons.append(f"告警率上升 {alert_increase_pct:.1f}%")
    if fps_drop_pct is not None and fps_drop_pct > float(
        record.stop_loss_fps_drop_pct or 0.0
    ):
        reasons.append(f"FPS 下降 {fps_drop_pct:.1f}%")
    if hit_rate_drop_pct is not None and hit_rate_drop_pct > float(
        record.stop_loss_hit_rate_drop_pct or 0.0
    ):
        reasons.append(f"命中率下降 {hit_rate_drop_pct:.1f}%")

    record.stop_loss_triggered = bool(reasons)
    record.stop_loss_reason = "；".join(reasons)
    if record.stop_loss_triggered:
        record.runtime_status = "建议止损"
        record.promote_ready = False
        record.recommendation = "建议止损"
        record.suggestions = [
            f"当前触发止损：{record.stop_loss_reason}",
            "建议先观察摄像头策略、告警规则和 ROI 设置是否造成异常放大。",
            "若确认是模型问题，建议停止灰度并回到上一稳定模型。",
        ]
    else:
        record.runtime_status = "可转正式发布"
        record.promote_ready = True
        record.recommendation = "建议转正式发布"
        record.suggestions = [
            "线上指标未触发止损阈值，可进入正式发布流程。",
            "正式发布前建议再观察上线后 30 分钟和 2 小时窗口。",
            "若站点负载较高，优先在同站点摄像头批次中逐步放量。",
        ]

    record.summary = (
        f"{record.candidate_model_name} 相比 {record.baseline_model_name} 的线上评估："
        f"FPS {record.candidate_online_fps:.2f}/{record.baseline_online_fps:.2f}，"
        f"告警率 {record.candidate_online_alert_rate:.2f}/{record.baseline_online_alert_rate:.2f}，"
        f"命中率 {record.candidate_online_hit_rate:.2f}/{record.baseline_online_hit_rate:.2f}；"
        f"结论：{record.runtime_status}。"
    )
    return _persist_ab_record(record, project_root=project_root)


def promote_model_ab_experiment(
    experiment_id: str,
    *,
    config=None,
    approved_by: str = "",
    note: str = "",
    operator: str | None = None,
    project_root: str | Path | None = None,
) -> ModelABExperimentRecord:
    record = evaluate_model_ab_experiment(experiment_id, project_root=project_root)
    if record.stop_loss_triggered:
        raise ValueError(
            f"当前实验已触发止损，不能转正式发布：{record.stop_loss_reason or '请先复核线上指标'}"
        )
    if not record.promote_ready:
        raise ValueError("当前实验尚未达到转正式发布条件，请先补充线上指标并完成评估。")
    resolved_operator = resolve_ops_operator(operator)
    release = _facade().publish_model_gray_release(
        record.candidate_model_path,
        config=config,
        dataset_path=record.dataset_path,
        operator=resolved_operator,
        note=note or f"由 A/B 灰度实验 {record.experiment_id} 转正式发布",
        stage="A/B 转正式发布",
        approved_by=str(approved_by or resolved_operator),
        release_signature=_hub._sha1_text(
            record.experiment_id + record.candidate_model_path
        )[:12],
        project_root=project_root,
    )
    record.promoted_release_id = str(release.release_id or "")
    record.promoted_at = str(release.released_at or _hub._now_text())
    record.applied_as_default = True
    record.promote_ready = False
    record.runtime_status = "已转正式发布"
    record.recommendation = "已转正式发布"
    record.summary = f"A/B 实验 {record.experiment_id} 已转正式发布，发布记录 {record.promoted_release_id}。"
    record.suggestions = [
        "建议继续观察发布后 30 分钟、2 小时和 24 小时窗口。",
        "若线上风险升高，可直接进入回滚审批流。",
    ]
    return _persist_ab_record(record, project_root=project_root)


__all__ = [
    "list_model_ab_experiments",
    "mark_model_ab_experiment_applied",
    "update_model_ab_runtime_metrics",
    "evaluate_model_ab_experiment",
    "promote_model_ab_experiment",
]
