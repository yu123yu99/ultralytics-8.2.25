import json
import os
import time
from datetime import datetime

import pytest

from yolov8.utils import model_artifacts as artifacts


class _DummyConfig:
    def __init__(self, data: dict):
        self._data = data

    def get(self, key: str, default=None):
        value = self._data
        for part in key.split("."):
            if not isinstance(value, dict) or part not in value:
                return default
            value = value[part]
        return value

    def get_model_path(self, default: str = "yolov8/weights/yolov8n.pt") -> str:
        return self.get("prediction.model_path", default) or default

    def get_training_model_path(self, default: str = "") -> str:
        return self.get("training.model_path", default) or default


def _make_record(
    name: str,
    *,
    modified_at: float,
    source_kind: str = "archived_training",
    source_label: str = "训练归档",
    is_prediction: bool = False,
    is_training: bool = False,
):
    return artifacts.UnifiedModelRecord(
        relative_path=f"yolov8/weights/{name}",
        absolute_path=f"/tmp/{name}",
        name=name,
        size_bytes=1,
        modified_at=modified_at,
        source_kind=source_kind,
        source_label=source_label,
        is_current_prediction=is_prediction,
        is_current_training=is_training,
    )


def test_sync_training_run_models_copies_best_and_last_to_unified_dir(tmp_path):
    save_dir = tmp_path / "runs" / "detect" / "shape3"
    weights_dir = save_dir / "weights"
    weights_dir.mkdir(parents=True)
    (weights_dir / "best.pt").write_bytes(b"best")
    (weights_dir / "last.pt").write_bytes(b"last")

    result = artifacts.sync_training_run_models(save_dir, project_root=tmp_path)

    assert result.primary_rel_path == "yolov8/weights/shape3_best.pt"
    assert result.copied_rel_paths == [
        "yolov8/weights/shape3_best.pt",
        "yolov8/weights/shape3_last.pt",
    ]
    assert (tmp_path / "yolov8" / "weights" / "shape3_best.pt").read_bytes() == b"best"
    assert (tmp_path / "yolov8" / "weights" / "shape3_last.pt").read_bytes() == b"last"


def test_sync_training_run_models_writes_inferred_task_type_metadata(tmp_path):
    save_dir = tmp_path / "runs" / "segment" / "parts"
    weights_dir = save_dir / "weights"
    weights_dir.mkdir(parents=True)
    (weights_dir / "best.pt").write_bytes(b"segment-best")

    result = artifacts.sync_training_run_models(save_dir, project_root=tmp_path)
    metadata_path = artifacts.resolve_model_library_metadata_path(tmp_path)
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))

    assert result.primary_rel_path == "yolov8/weights/parts_best.pt"
    assert payload["models"]["yolov8/weights/parts_best.pt"]["task_type"] == "segment"


def test_sync_training_run_models_supports_external_checkpoint_extensions(tmp_path):
    save_dir = tmp_path / "runs" / "detect" / "yolox_trial"
    weights_dir = save_dir / "weights"
    weights_dir.mkdir(parents=True)
    (weights_dir / "best.pth").write_bytes(b"best-pth")
    (weights_dir / "last.pth").write_bytes(b"last-pth")
    (weights_dir / "best.pdparams").write_bytes(b"best-paddle")

    result = artifacts.sync_training_run_models(save_dir, project_root=tmp_path)

    assert result.primary_rel_path in {
        "yolov8/weights/yolox_trial_best.pth",
        "yolov8/weights/yolox_trial_best.pdparams",
    }
    assert len(result.copied_rel_paths) >= 2
    assert any(path.endswith("yolox_trial_best.pth") or path.endswith("yolox_trial_best.pdparams") for path in result.copied_rel_paths)


def test_find_preferred_trained_model_uses_config_then_latest_best(tmp_path):
    unified_dir = tmp_path / "yolov8" / "weights"
    unified_dir.mkdir(parents=True)
    older = unified_dir / "shape2_best.pt"
    newer = unified_dir / "shape4_best.pt"
    older.write_bytes(b"older")
    newer.write_bytes(b"newer")
    now = time.time()
    os.utime(older, (now - 60, now - 60))
    os.utime(newer, (now, now))

    cfg = _DummyConfig({"training": {"model_path": "yolov8/weights/shape2_best.pt"}})
    assert artifacts.find_preferred_trained_model(cfg, project_root=tmp_path) == "yolov8/weights/shape2_best.pt"

    cfg = _DummyConfig({"training": {"model_path": "yolov8/weights/missing_best.pt"}})
    assert artifacts.find_preferred_trained_model(cfg, project_root=tmp_path) == "yolov8/weights/shape4_best.pt"


def test_sanitize_artifact_prefix_returns_safe_default():
    assert artifacts.sanitize_artifact_prefix("  ") == "train"
    assert artifacts.sanitize_artifact_prefix("shape 实验 #1") == "shape_1"


def test_resolve_available_model_path_recovers_from_missing_prediction_default(tmp_path):
    unified_dir = tmp_path / "yolov8" / "weights"
    unified_dir.mkdir(parents=True)
    available = unified_dir / "manual_custom.pt"
    available.write_bytes(b"manual")

    cfg = _DummyConfig({"prediction": {"model_path": "yolov8/weights/missing_default.pt"}})

    assert artifacts.resolve_available_model_path(cfg, project_root=tmp_path) == "yolov8/weights/manual_custom.pt"

    cfg = _DummyConfig({"prediction": {"model_path": "yolov8/weights/manual_custom.pt"}})

    assert artifacts.resolve_available_model_path(cfg, project_root=tmp_path) == "yolov8/weights/manual_custom.pt"


def test_validate_unified_model_path_accepts_supported_existing_file(tmp_path):
    unified_dir = tmp_path / "yolov8" / "weights"
    unified_dir.mkdir(parents=True)
    model = unified_dir / "runtime_best.pdparams"
    model.write_bytes(b"paddle")

    result = artifacts.validate_unified_model_path(
        "yolov8/weights/runtime_best.pdparams",
        project_root=tmp_path,
    )

    assert result.ok is True
    assert result.model_path == "yolov8/weights/runtime_best.pdparams"
    assert result.resolved_path == model.resolve()
    assert result.error == ""


def test_validate_unified_model_path_rejects_missing_file(tmp_path):
    result = artifacts.validate_unified_model_path(
        "yolov8/weights/missing_best.pt",
        project_root=tmp_path,
    )

    assert result.ok is False
    assert result.model_path == "yolov8/weights/missing_best.pt"
    assert "不存在" in result.error


def test_validate_unified_model_path_rejects_unsupported_extension(tmp_path):
    unified_dir = tmp_path / "yolov8" / "weights"
    unified_dir.mkdir(parents=True)
    model = unified_dir / "bad_model.onnx"
    model.write_bytes(b"onnx")

    result = artifacts.validate_unified_model_path(
        "yolov8/weights/bad_model.onnx",
        project_root=tmp_path,
    )

    assert result.ok is False
    assert result.resolved_path == model.resolve()
    assert ".onnx" in result.error


def test_sync_training_run_models_avoids_collision_for_same_run_name(tmp_path):
    first_dir = tmp_path / "runs" / "detect" / "shape"
    second_dir = tmp_path / "runs" / "segment" / "shape"
    (first_dir / "weights").mkdir(parents=True)
    (second_dir / "weights").mkdir(parents=True)
    (first_dir / "weights" / "best.pt").write_bytes(b"detect-best")
    (second_dir / "weights" / "best.pt").write_bytes(b"segment-best")

    first = artifacts.sync_training_run_models(first_dir, project_root=tmp_path)
    second = artifacts.sync_training_run_models(second_dir, project_root=tmp_path)

    assert first.primary_rel_path == "yolov8/weights/shape_best.pt"
    assert second.primary_rel_path == "yolov8/weights/segment_shape_best.pt"
    assert (tmp_path / "yolov8" / "weights" / "shape_best.pt").read_bytes() == b"detect-best"
    assert (tmp_path / "yolov8" / "weights" / "segment_shape_best.pt").read_bytes() == b"segment-best"


def test_archive_historical_training_models_scans_runs_directory(tmp_path):
    old_dir = tmp_path / "runs" / "detect" / "shape2"
    new_dir = tmp_path / "runs" / "detect" / "shape4"
    (old_dir / "weights").mkdir(parents=True)
    (new_dir / "weights").mkdir(parents=True)
    (old_dir / "weights" / "best.pt").write_bytes(b"old-best")
    (new_dir / "weights" / "best.pt").write_bytes(b"new-best")
    now = time.time()
    os.utime(old_dir / "weights" / "best.pt", (now - 120, now - 120))
    os.utime(new_dir / "weights" / "best.pt", (now, now))

    result = artifacts.archive_historical_training_models(project_root=tmp_path)

    assert result.discovered_runs == 2
    assert result.archived_runs == 2
    assert result.archived_rel_paths == [
        "yolov8/weights/shape4_best.pt",
        "yolov8/weights/shape2_best.pt",
    ]
    assert result.primary_rel_paths == [
        "yolov8/weights/shape4_best.pt",
        "yolov8/weights/shape2_best.pt",
    ]


def test_list_unified_models_marks_sources_defaults_and_metadata(tmp_path):
    unified_dir = tmp_path / "yolov8" / "weights"
    unified_dir.mkdir(parents=True)
    (unified_dir / "yolov8n.pt").write_bytes(b"base")
    (unified_dir / "yolo26n-seg.pt").write_bytes(b"yolo26")
    (unified_dir / "shape3_best.pt").write_bytes(b"trained")
    (unified_dir / "manual_custom.pt").write_bytes(b"manual")
    artifacts.update_model_library_metadata(
        "yolov8/weights/manual_custom.pt",
        task_type="pose",
        tags=["夜间", "巡检"],
        note="用于夜班产线验证",
        project_root=tmp_path,
    )

    cfg = _DummyConfig(
        {
            "prediction": {"model_path": "yolov8/weights/yolov8n.pt"},
            "training": {"model_path": "yolov8/weights/shape3_best.pt"},
        }
    )

    records = artifacts.list_unified_models(cfg, project_root=tmp_path)
    by_name = {record.name: record for record in records}

    assert by_name["yolov8n.pt"].source_label == "基础模型"
    assert by_name["yolov8n.pt"].is_current_prediction is True
    assert by_name["yolov8n.pt"].task_type == "detect"
    assert by_name["yolo26n-seg.pt"].source_label == "基础模型"
    assert by_name["yolo26n-seg.pt"].task_type == "segment"
    assert by_name["shape3_best.pt"].source_label == "训练归档"
    assert by_name["shape3_best.pt"].is_current_training is True
    assert by_name["manual_custom.pt"].source_label == "手动入库"
    assert by_name["manual_custom.pt"].task_type == "pose"
    assert by_name["manual_custom.pt"].task_label == "姿态估计"
    assert by_name["manual_custom.pt"].tags == ["夜间", "巡检"]
    assert by_name["manual_custom.pt"].note == "用于夜班产线验证"


def test_list_unified_models_includes_external_checkpoint_extensions(tmp_path):
    unified_dir = tmp_path / "yolov8" / "weights"
    unified_dir.mkdir(parents=True)
    (unified_dir / "yolox_s_best.pth").write_bytes(b"yolox")
    (unified_dir / "yolov4_best.weights").write_bytes(b"darknet")
    (unified_dir / "ppyoloe_plus_crn_s_80e_coco_best.pdparams").write_bytes(b"ppyoloe")

    records = artifacts.list_unified_models(project_root=tmp_path)
    by_name = {record.name: record for record in records}

    assert by_name["yolox_s_best.pth"].source_label == "训练归档"
    assert by_name["yolox_s_best.pth"].task_type == "detect"
    assert by_name["yolov4_best.weights"].source_label == "训练归档"
    assert by_name["yolov4_best.weights"].task_type == "detect"
    assert by_name["ppyoloe_plus_crn_s_80e_coco_best.pdparams"].source_label == "训练归档"
    assert by_name["ppyoloe_plus_crn_s_80e_coco_best.pdparams"].task_type == "detect"


def test_model_validation_history_is_recorded_and_ranked(tmp_path):
    unified_dir = tmp_path / "yolov8" / "weights"
    unified_dir.mkdir(parents=True)
    (unified_dir / "a_best.pt").write_bytes(b"a")
    (unified_dir / "b_best.pt").write_bytes(b"b")

    first = artifacts.record_model_validation_result(
        "yolov8/weights/a_best.pt",
        "data/a.yaml",
        {"mAP50": 0.81, "mAP50-95": 0.52, "Precision": 0.76, "Recall": 0.72},
        project_root=tmp_path,
        checked_at=datetime(2026, 4, 20, 9, 30, 0),
    )
    artifacts.record_model_validation_result(
        "yolov8/weights/b_best.pt",
        "data/b.yaml",
        {"mAP50": 0.86, "mAP50-95": 0.55, "Precision": 0.79, "Recall": 0.75},
        project_root=tmp_path,
        checked_at=datetime(2026, 4, 20, 10, 0, 0),
    )

    assert first.checked_at == "2026-04-20 09:30:00"
    history = artifacts.list_model_validation_history(
        "yolov8/weights/a_best.pt",
        project_root=tmp_path,
    )
    assert len(history) == 1
    assert history[0].map50 == pytest.approx(0.81)
    assert history[0].dataset_path == "data/a.yaml"

    records = artifacts.list_unified_models(project_root=tmp_path)
    by_name = {record.name: record for record in records}
    assert by_name["a_best.pt"].latest_validation.map50 == pytest.approx(0.81)
    assert by_name["b_best.pt"].best_validation.map50 == pytest.approx(0.86)

    ranked = artifacts.rank_model_validation_records(records)
    assert [record.name for record in ranked] == ["b_best.pt", "a_best.pt"]


def test_delete_unified_model_blocks_current_default_and_deletes_regular_model(tmp_path):
    unified_dir = tmp_path / "yolov8" / "weights"
    unified_dir.mkdir(parents=True)
    (unified_dir / "yolov8n.pt").write_bytes(b"base")
    (unified_dir / "manual_custom.pt").write_bytes(b"manual")
    artifacts.update_model_library_metadata(
        "yolov8/weights/manual_custom.pt",
        task_type="segment",
        tags=["产线"],
        note="待删除",
        project_root=tmp_path,
    )

    cfg = _DummyConfig({"prediction": {"model_path": "yolov8/weights/yolov8n.pt"}})

    with pytest.raises(ValueError):
        artifacts.delete_unified_model("yolov8/weights/yolov8n.pt", config=cfg, project_root=tmp_path)

    deleted_rel_path = artifacts.delete_unified_model(
        "yolov8/weights/manual_custom.pt",
        config=cfg,
        project_root=tmp_path,
    )

    metadata_path = artifacts.resolve_model_library_metadata_path(tmp_path)
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))

    assert deleted_rel_path == "yolov8/weights/manual_custom.pt"
    assert not (unified_dir / "manual_custom.pt").exists()
    assert "yolov8/weights/manual_custom.pt" not in payload["models"]


def test_select_archived_model_cleanup_records_keeps_latest_groups_and_protects_defaults():
    records = [
        _make_record("shape5_best.pt", modified_at=50.0),
        _make_record("shape5_last.pt", modified_at=49.0),
        _make_record("shape4_best.pt", modified_at=40.0),
        _make_record("shape3_best.pt", modified_at=30.0, is_training=True),
        _make_record("manual_custom.pt", modified_at=20.0, source_kind="manual", source_label="手动入库"),
        _make_record("shape2_best.pt", modified_at=10.0),
    ]

    cleanup_records = artifacts.select_archived_model_cleanup_records(records, keep_latest_groups=1)

    assert [record.name for record in cleanup_records] == ["shape4_best.pt", "shape2_best.pt"]


def test_model_validation_history_preserves_task_profile_fields(tmp_path):
    unified_dir = tmp_path / "yolov8" / "weights"
    unified_dir.mkdir(parents=True)
    (unified_dir / "yolov8n-cls.pt").write_bytes(b"cls")

    record = artifacts.record_model_validation_result(
        "yolov8/weights/yolov8n-cls.pt",
        "datasets/classify",
        {
            "task_type": "classify",
            "family": "yolov8",
            "version": "YOLOV8",
            "Top1": 0.9312,
            "Top5": 0.9921,
            "mAP50": 0.9312,
            "mAP50-95": 0.9921,
            "Precision": 0.9312,
            "Recall": 0.9921,
            "primary_metric_label": "Top1",
            "Box/mAP50": 0.0,
        },
        project_root=tmp_path,
        checked_at=datetime(2026, 4, 20, 12, 0, 0),
    )

    history = artifacts.list_model_validation_history(
        "yolov8/weights/yolov8n-cls.pt",
        project_root=tmp_path,
    )
    records = artifacts.list_unified_models(project_root=tmp_path)

    assert record.task_type == "classify"
    assert record.family == "yolov8"
    assert record.primary_metric_label == "Top1"
    assert history[0].extra_metrics["Top1"] == pytest.approx(0.9312)
    assert records[0].task_type == "classify"


def test_rank_model_validation_records_uses_primary_metric_label(tmp_path):
    unified_dir = tmp_path / "yolov8" / "weights"
    unified_dir.mkdir(parents=True)
    (unified_dir / "cls_a.pt").write_bytes(b"a")
    (unified_dir / "cls_b.pt").write_bytes(b"b")

    artifacts.record_model_validation_result(
        "yolov8/weights/cls_a.pt",
        "datasets/classify",
        {
            "task_type": "classify",
            "family": "yolov8",
            "version": "YOLOv8",
            "Top1": 0.87,
            "Top5": 0.95,
            "mAP50": 0.87,
            "mAP50-95": 0.95,
            "Precision": 0.87,
            "Recall": 0.95,
            "primary_metric_label": "Top1",
        },
        project_root=tmp_path,
    )
    artifacts.record_model_validation_result(
        "yolov8/weights/cls_b.pt",
        "datasets/classify",
        {
            "task_type": "classify",
            "family": "yolov8",
            "version": "YOLOv8",
            "Top1": 0.91,
            "Top5": 0.97,
            "mAP50": 0.91,
            "mAP50-95": 0.97,
            "Precision": 0.91,
            "Recall": 0.97,
            "primary_metric_label": "Top1",
        },
        project_root=tmp_path,
    )

    ranked = artifacts.rank_model_validation_records(artifacts.list_unified_models(project_root=tmp_path))
    assert [record.name for record in ranked] == ["cls_b.pt", "cls_a.pt"]


def test_normalize_root_level_model_files_moves_root_models_into_unified_dir(tmp_path):
    root_model = tmp_path / "yolo26n.pt"
    root_export = tmp_path / "yolov8n.onnx"
    root_model.write_bytes(b"weights")
    root_export.write_bytes(b"onnx")

    moved = artifacts.normalize_root_level_model_files(project_root=tmp_path)

    assert "yolov8/weights/yolo26n.pt" in moved
    assert "yolov8/weights/yolov8n.onnx" in moved
    assert not root_model.exists()
    assert not root_export.exists()
    assert (tmp_path / "yolov8" / "weights" / "yolo26n.pt").read_bytes() == b"weights"
    assert (tmp_path / "yolov8" / "weights" / "yolov8n.onnx").read_bytes() == b"onnx"


def test_model_listing_accepts_missing_project_root_without_creating_it(tmp_path):
    missing_root = tmp_path / "fresh-install"

    assert artifacts.normalize_root_level_model_files(project_root=missing_root) == []
    assert artifacts.list_unified_models(project_root=missing_root) == []
    assert not missing_root.exists()


def test_normalize_root_level_model_files_deduplicates_same_named_artifacts(tmp_path):
    unified_dir = tmp_path / "yolov8" / "weights"
    unified_dir.mkdir(parents=True)
    (unified_dir / "yolo26n.pt").write_bytes(b"same")
    root_duplicate = tmp_path / "yolo26n.pt"
    root_duplicate.write_bytes(b"same")
    root_conflict = tmp_path / "yolov10n.pt"
    root_conflict.write_bytes(b"root-version")
    (unified_dir / "yolov10n.pt").write_bytes(b"other-version")

    moved = artifacts.normalize_root_level_model_files(project_root=tmp_path)

    assert not root_duplicate.exists()
    assert not root_conflict.exists()
    assert "yolov8/weights/yolo26n.pt" in moved
    assert any(item.endswith("yolov10n_root_1.pt") for item in moved)
    assert (unified_dir / "yolov10n.pt").read_bytes() == b"other-version"
    assert (unified_dir / "yolov10n_root_1.pt").read_bytes() == b"root-version"
