from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from yolov8.utils.model_artifacts import record_model_validation_result
from yolov8.utils import ops_asset_ab as ab_module
from yolov8.utils.ops_asset_ab import (
    create_model_ab_experiment,
    evaluate_model_ab_experiment,
    promote_model_ab_experiment,
    update_model_ab_runtime_metrics,
)


def _prepare_weights(tmp_path: Path) -> None:
    weights_dir = tmp_path / "yolov8" / "weights"
    weights_dir.mkdir(parents=True)
    (weights_dir / "baseline.pt").write_bytes(b"baseline")
    (weights_dir / "candidate.pt").write_bytes(b"candidate")


def test_model_ab_phase2_can_evaluate_and_promote(monkeypatch, tmp_path):
    _prepare_weights(tmp_path)
    record_model_validation_result(
        "yolov8/weights/baseline.pt",
        "data/factory.yaml",
        {"mAP50": 0.81, "Precision": 0.80, "Recall": 0.79},
        project_root=tmp_path,
        checked_at=datetime(2026, 4, 25, 9, 0, 0),
    )
    record_model_validation_result(
        "yolov8/weights/candidate.pt",
        "data/factory.yaml",
        {"mAP50": 0.86, "Precision": 0.84, "Recall": 0.82},
        project_root=tmp_path,
        checked_at=datetime(2026, 4, 25, 10, 0, 0),
    )

    experiment = create_model_ab_experiment(
        "yolov8/weights/candidate.pt",
        baseline_model_path="yolov8/weights/baseline.pt",
        site_name="一号站点",
        camera_name="cam_01",
        traffic_ratio=35,
        project_root=tmp_path,
    )
    update_model_ab_runtime_metrics(
        experiment.experiment_id,
        baseline_fps=25.0,
        candidate_fps=24.5,
        baseline_alert_rate=3.0,
        candidate_alert_rate=3.2,
        baseline_hit_rate=91.0,
        candidate_hit_rate=92.0,
        project_root=tmp_path,
    )
    evaluated = evaluate_model_ab_experiment(experiment.experiment_id, project_root=tmp_path)
    assert evaluated.runtime_status == "可转正式发布"
    assert evaluated.promote_ready is True

    monkeypatch.setattr(
        ab_module,
        "publish_model_gray_release",
        lambda *args, **kwargs: SimpleNamespace(
            release_id="release_ab_001",
            released_at="2026-04-25 12:00:00",
            model_path="yolov8/weights/candidate.pt",
        ),
    )
    promoted = promote_model_ab_experiment(
        experiment.experiment_id,
        config=object(),
        approved_by="运维主管",
        note="A/B 达标转正式",
        project_root=tmp_path,
    )
    assert promoted.promoted_release_id == "release_ab_001"
    assert promoted.applied_as_default is True
    assert promoted.runtime_status == "已转正式发布"


def test_model_ab_phase2_triggers_stop_loss(tmp_path):
    _prepare_weights(tmp_path)
    record_model_validation_result(
        "yolov8/weights/baseline.pt",
        "data/factory.yaml",
        {"mAP50": 0.81, "Precision": 0.80, "Recall": 0.79},
        project_root=tmp_path,
        checked_at=datetime(2026, 4, 25, 9, 0, 0),
    )
    record_model_validation_result(
        "yolov8/weights/candidate.pt",
        "data/factory.yaml",
        {"mAP50": 0.86, "Precision": 0.84, "Recall": 0.82},
        project_root=tmp_path,
        checked_at=datetime(2026, 4, 25, 10, 0, 0),
    )

    experiment = create_model_ab_experiment(
        "yolov8/weights/candidate.pt",
        baseline_model_path="yolov8/weights/baseline.pt",
        project_root=tmp_path,
    )
    update_model_ab_runtime_metrics(
        experiment.experiment_id,
        baseline_fps=30.0,
        candidate_fps=20.0,
        baseline_alert_rate=2.0,
        candidate_alert_rate=3.2,
        baseline_hit_rate=94.0,
        candidate_hit_rate=80.0,
        stop_loss_alert_increase_pct=20.0,
        stop_loss_fps_drop_pct=15.0,
        stop_loss_hit_rate_drop_pct=10.0,
        project_root=tmp_path,
    )
    evaluated = evaluate_model_ab_experiment(experiment.experiment_id, project_root=tmp_path)
    assert evaluated.stop_loss_triggered is True
    assert evaluated.runtime_status == "建议止损"
    assert "告警率上升" in evaluated.stop_loss_reason or "FPS 下降" in evaluated.stop_loss_reason
