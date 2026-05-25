from datetime import datetime
from pathlib import Path

from yolov8.utils.model_artifacts import record_model_validation_result
from yolov8.utils.ops_asset_ab import (
    create_model_ab_experiment,
    list_model_ab_experiments,
    mark_model_ab_experiment_applied,
)


def _prepare_weights(tmp_path: Path) -> None:
    weights_dir = tmp_path / "yolov8" / "weights"
    weights_dir.mkdir(parents=True)
    (weights_dir / "baseline.pt").write_bytes(b"baseline")
    (weights_dir / "candidate.pt").write_bytes(b"candidate")


def test_model_ab_experiment_records_and_marks_applied(tmp_path):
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

    assert experiment.candidate_model_name == "candidate.pt"
    assert experiment.baseline_model_name == "baseline.pt"
    assert experiment.recommendation in {"建议优先灰度", "建议小流量试验"}
    assert experiment.report_path

    listed = list_model_ab_experiments(project_root=tmp_path)
    assert listed
    assert listed[0].experiment_id == experiment.experiment_id

    applied = mark_model_ab_experiment_applied(experiment.experiment_id, project_root=tmp_path)
    assert applied.applied_as_default is True
    assert list_model_ab_experiments(project_root=tmp_path)[0].applied_as_default is True


def test_model_ab_experiment_uses_task_aware_primary_metric(tmp_path):
    weights_dir = tmp_path / "yolov8" / "weights"
    weights_dir.mkdir(parents=True)
    (weights_dir / "baseline_cls.pt").write_bytes(b"baseline-cls")
    (weights_dir / "candidate_cls.pt").write_bytes(b"candidate-cls")

    record_model_validation_result(
        "yolov8/weights/baseline_cls.pt",
        "data/classify",
        {
            "task_type": "classify",
            "Top1": 0.87,
            "Top5": 0.97,
            "primary_metric_label": "Top1",
        },
        project_root=tmp_path,
        checked_at=datetime(2026, 4, 25, 9, 0, 0),
    )
    record_model_validation_result(
        "yolov8/weights/candidate_cls.pt",
        "data/classify",
        {
            "task_type": "classify",
            "Top1": 0.91,
            "Top5": 0.985,
            "primary_metric_label": "Top1",
        },
        project_root=tmp_path,
        checked_at=datetime(2026, 4, 25, 10, 0, 0),
    )

    experiment = create_model_ab_experiment(
        "yolov8/weights/candidate_cls.pt",
        baseline_model_path="yolov8/weights/baseline_cls.pt",
        project_root=tmp_path,
    )

    assert experiment.primary_metric_label == "Top1"
    assert experiment.baseline_primary_metric == 0.87
    assert experiment.candidate_primary_metric == 0.91
    assert "Top1" in experiment.summary
    assert "Top1" in Path(experiment.report_path).read_text(encoding="utf-8")
