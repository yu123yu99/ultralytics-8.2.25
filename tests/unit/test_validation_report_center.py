from datetime import datetime
from pathlib import Path

from yolov8.utils.model_artifacts import record_model_validation_result
from yolov8.utils.ops_feature_hub import (
    build_validation_report_preview,
    export_validation_report_digest,
    generate_validation_report_bundle,
    list_validation_report_records,
    resolve_validation_report_dir,
)


def _prepare_model(root: Path, name: str) -> Path:
    weights_dir = root / "yolov8" / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    model_path = weights_dir / name
    model_path.write_bytes(b"model")
    return model_path


def test_validation_report_center_can_list_and_preview_records(tmp_path):
    _prepare_model(tmp_path, "factory_best.pt")
    record_model_validation_result(
        "yolov8/weights/factory_best.pt",
        "data/factory.yaml",
        {"mAP50": 0.91, "Precision": 0.88, "Recall": 0.86},
        project_root=tmp_path,
        checked_at=datetime(2026, 4, 20, 9, 0, 0),
    )

    bundle = generate_validation_report_bundle(
        "yolov8/weights/factory_best.pt",
        "data/factory.yaml",
        {
            "mAP50": 0.92,
            "mAP50-95": 0.67,
            "Precision": 0.89,
            "Recall": 0.87,
        },
        output_dir=tmp_path / "reports",
        project_root=tmp_path,
        checked_at=datetime(2026, 4, 20, 10, 0, 0),
    )

    records = list_validation_report_records(report_dir=tmp_path / "reports")

    assert len(records) == 1
    assert records[0].json_path == str(Path(bundle.json_path).resolve())
    assert records[0].model_path == "yolov8/weights/factory_best.pt"
    assert records[0].dataset_path == "data/factory.yaml"

    preview = build_validation_report_preview(records[0])
    assert "模型验证报告" in preview
    assert "factory_best.pt" in preview
    assert "data/factory.yaml" in preview
    assert "mAP50：0.9200" in preview


def test_validation_report_center_default_directory_is_stable(tmp_path):
    assert resolve_validation_report_dir(project_root=tmp_path) == tmp_path / "runs" / "reports" / "validation"


def test_validation_report_center_can_export_filtered_digest(tmp_path):
    _prepare_model(tmp_path, "factory_best.pt")
    _prepare_model(tmp_path, "line_best.pt")

    generate_validation_report_bundle(
        "yolov8/weights/factory_best.pt",
        "data/factory.yaml",
        {
            "mAP50": 0.92,
            "mAP50-95": 0.67,
            "Precision": 0.89,
            "Recall": 0.87,
        },
        output_dir=tmp_path / "reports",
        project_root=tmp_path,
        checked_at=datetime(2026, 4, 20, 10, 0, 0),
    )
    generate_validation_report_bundle(
        "yolov8/weights/line_best.pt",
        "data/line.yaml",
        {
            "mAP50": 0.84,
            "mAP50-95": 0.55,
            "Precision": 0.80,
            "Recall": 0.78,
        },
        output_dir=tmp_path / "reports",
        project_root=tmp_path,
        checked_at=datetime(2026, 4, 20, 11, 0, 0),
    )

    records = list_validation_report_records(report_dir=tmp_path / "reports")
    filtered = [record for record in records if "factory" in record.dataset_path]
    digest_path = export_validation_report_digest(
        filtered,
        output_path=tmp_path / "validation_digest.md",
        project_root=tmp_path,
    )

    digest_text = Path(digest_path).read_text(encoding="utf-8")
    assert "验证报告中心筛选摘要" in digest_text
    assert "报告数量：1" in digest_text
    assert "factory_best.pt" in digest_text
    assert "line_best.pt" not in digest_text


def test_validation_report_center_supports_classification_metrics(tmp_path):
    _prepare_model(tmp_path, "yolov8n-cls.pt")
    record_model_validation_result(
        "yolov8/weights/yolov8n-cls.pt",
        "datasets/classify",
        {
            "task_type": "classify",
            "Top1": 0.9321,
            "Top5": 0.9911,
            "mAP50": 0.9321,
            "mAP50-95": 0.9911,
            "Precision": 0.9321,
            "Recall": 0.9911,
            "primary_metric_label": "Top1",
        },
        project_root=tmp_path,
        checked_at=datetime(2026, 4, 20, 9, 0, 0),
    )

    generate_validation_report_bundle(
        "yolov8/weights/yolov8n-cls.pt",
        "datasets/classify",
        {
            "task_type": "classify",
            "Top1": 0.9456,
            "Top5": 0.9960,
            "mAP50": 0.9456,
            "mAP50-95": 0.9960,
            "Precision": 0.9456,
            "Recall": 0.9960,
            "primary_metric_label": "Top1",
        },
        output_dir=tmp_path / "reports",
        project_root=tmp_path,
        checked_at=datetime(2026, 4, 20, 10, 0, 0),
    )

    records = list_validation_report_records(report_dir=tmp_path / "reports")
    preview = build_validation_report_preview(records[0])
    digest_path = export_validation_report_digest(
        records,
        output_path=tmp_path / "classification_digest.md",
        project_root=tmp_path,
    )
    digest_text = Path(digest_path).read_text(encoding="utf-8")

    assert "图像分类" in preview
    assert "Top1：0.9456" in preview
    assert "Top5：0.9960" in preview
    assert "图像分类" in digest_text
    assert "Top1：0.9456" in digest_text
