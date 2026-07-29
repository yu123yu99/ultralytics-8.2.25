import errno
import json
from datetime import datetime
from pathlib import Path

import pytest

from yolov8.utils import ops_validation_reports as validation_reports
from yolov8.utils.common import staged_artifact_transaction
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


def test_validation_report_bundle_preserves_same_second_runs(tmp_path):
    _prepare_model(tmp_path, "factory_best.pt")
    checked_at = datetime(2026, 4, 20, 10, 0, 0)
    output_dir = tmp_path / "reports"

    first = generate_validation_report_bundle(
        "yolov8/weights/factory_best.pt",
        "data/factory.yaml",
        {"mAP50": 0.91},
        output_dir=output_dir,
        project_root=tmp_path,
        checked_at=checked_at,
    )
    second = generate_validation_report_bundle(
        "yolov8/weights/factory_best.pt",
        "data/factory.yaml",
        {"mAP50": 0.73},
        output_dir=output_dir,
        project_root=tmp_path,
        checked_at=checked_at,
    )

    first_paths = {first.markdown_path, first.html_path, first.pdf_path, first.json_path}
    second_paths = {second.markdown_path, second.html_path, second.pdf_path, second.json_path}
    assert first_paths.isdisjoint(second_paths)
    assert all(Path(path).is_file() for path in first_paths | second_paths)
    assert json.loads(Path(first.json_path).read_text(encoding="utf-8"))["metrics"]["mAP50"] == 0.91
    assert json.loads(Path(second.json_path).read_text(encoding="utf-8"))["metrics"]["mAP50"] == 0.73
    assert len(list_validation_report_records(report_dir=output_dir)) == 2
    assert not list(output_dir.glob(".*.lock"))
    assert not list(output_dir.glob(".*.tmp.*"))


def test_validation_report_bundle_rolls_back_partial_files_on_writer_failure(tmp_path, monkeypatch):
    _prepare_model(tmp_path, "factory_best.pt")
    output_dir = tmp_path / "reports"

    def _raise_pdf_error(*_args, **_kwargs):
        raise RuntimeError("pdf writer interrupted")

    monkeypatch.setattr(validation_reports, "_write_pdf_report", _raise_pdf_error)

    with pytest.raises(RuntimeError, match="pdf writer interrupted"):
        generate_validation_report_bundle(
            "yolov8/weights/factory_best.pt",
            "data/factory.yaml",
            {"mAP50": 0.91},
            output_dir=output_dir,
            project_root=tmp_path,
            checked_at=datetime(2026, 4, 20, 10, 0, 0),
        )

    assert output_dir.is_dir()
    assert list(output_dir.iterdir()) == []


def test_validation_report_bundle_retries_transient_commit_conflict(
    tmp_path,
    monkeypatch,
):
    _prepare_model(tmp_path, "factory_best.pt")
    output_dir = tmp_path / "reports"
    real_replace = staged_artifact_transaction.os.replace
    attempts = 0

    def transient_replace(source, destination):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise PermissionError("simulated sharing conflict")
        return real_replace(source, destination)

    monkeypatch.setattr(
        staged_artifact_transaction.os,
        "replace",
        transient_replace,
    )

    bundle = generate_validation_report_bundle(
        "yolov8/weights/factory_best.pt",
        "data/factory.yaml",
        {"mAP50": 0.91},
        output_dir=output_dir,
        project_root=tmp_path,
        checked_at=datetime(2026, 4, 20, 10, 0, 0),
    )

    assert attempts == 5
    assert all(
        Path(path).is_file()
        for path in (
            bundle.markdown_path,
            bundle.html_path,
            bundle.pdf_path,
            bundle.json_path,
        )
    )
    assert not list(output_dir.glob(".*.tmp.*"))
    assert not list(output_dir.glob(".*.backup_*"))


def test_validation_report_bundle_rolls_back_late_commit_failure(
    tmp_path,
    monkeypatch,
):
    _prepare_model(tmp_path, "factory_best.pt")
    output_dir = tmp_path / "reports"
    real_replace = staged_artifact_transaction.os.replace

    def fail_html_commit(source, destination):
        if Path(destination).suffix == ".html":
            raise OSError(errno.ENOSPC, "simulated full disk")
        return real_replace(source, destination)

    monkeypatch.setattr(
        staged_artifact_transaction.os,
        "replace",
        fail_html_commit,
    )

    with pytest.raises(OSError) as raised:
        generate_validation_report_bundle(
            "yolov8/weights/factory_best.pt",
            "data/factory.yaml",
            {"mAP50": 0.91},
            output_dir=output_dir,
            project_root=tmp_path,
            checked_at=datetime(2026, 4, 20, 10, 0, 0),
        )

    assert raised.value.errno == errno.ENOSPC
    assert output_dir.is_dir()
    assert list(output_dir.iterdir()) == []


def test_validation_report_preview_recovers_from_invalid_utf8_markdown(tmp_path):
    _prepare_model(tmp_path, "factory_best.pt")
    bundle = generate_validation_report_bundle(
        "yolov8/weights/factory_best.pt",
        "data/factory.yaml",
        {"mAP50": 0.91},
        output_dir=tmp_path / "reports",
        project_root=tmp_path,
        checked_at=datetime(2026, 4, 20, 10, 0, 0),
    )
    Path(bundle.markdown_path).write_bytes(b"\xff\xfe\xfa")

    record = list_validation_report_records(report_dir=tmp_path / "reports")[0]
    preview = build_validation_report_preview(record)

    assert "factory_best.pt" in preview
    assert "Markdown 摘要读取失败" in preview


def test_validation_report_index_skips_malformed_json(tmp_path):
    report_dir = tmp_path / "reports"
    report_dir.mkdir()
    (report_dir / "broken.json").write_text("{not-json", encoding="utf-8")

    assert list_validation_report_records(report_dir=report_dir) == []


def test_validation_report_index_tolerates_file_removed_after_read(tmp_path, monkeypatch):
    report_dir = tmp_path / "reports"
    report_dir.mkdir()
    json_path = report_dir / "raced.json"
    json_path.write_text(
        json.dumps(
            {
                "title": "模型验证报告",
                "model_path": "yolov8/weights/raced.pt",
                "dataset_path": "data/raced.yaml",
                "metrics": {"mAP50": 0.5},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    original_read_json = validation_reports._read_json

    def _read_then_remove(path, default):
        payload = original_read_json(path, default)
        path.unlink()
        return payload

    monkeypatch.setattr(validation_reports, "_read_json", _read_then_remove)

    records = list_validation_report_records(report_dir=report_dir)

    assert len(records) == 1
    assert records[0].generated_at == "1970-01-01 00:00:00"
    assert records[0].model_path.endswith("raced.pt")


def test_validation_report_digest_keeps_previous_file_when_temp_write_fails(tmp_path, monkeypatch):
    target = tmp_path / "validation_digest.md"
    target.write_text("previous digest\n", encoding="utf-8")
    original_write_text = Path.write_text

    def _fail_temporary_write(path, *args, **kwargs):
        if path.parent == tmp_path and path.name.startswith(".validation_digest."):
            raise OSError("digest disk unavailable")
        return original_write_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", _fail_temporary_write)

    with pytest.raises(OSError, match="digest disk unavailable"):
        export_validation_report_digest([], output_path=target, project_root=tmp_path)

    assert target.read_text(encoding="utf-8") == "previous digest\n"
    assert list(tmp_path.iterdir()) == [target]
