from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from yolov8.utils import ops_governance_storage as storage
from yolov8.utils.ops_dataset_governance import (
    create_dataset_governance_tasks,
    list_dataset_governance_tasks,
    update_dataset_governance_task,
)
from yolov8.utils.ops_feature_hub import record_stability_sample, list_stability_samples


class ExplodingFloat:
    def __float__(self) -> float:
        raise OverflowError("not a finite float")


def test_dataset_governance_coerces_partial_quality_records(tmp_path):
    record = SimpleNamespace(
        dataset_key="",
        image_dir=None,
        bad_images="2",
        empty_labels="bad",
        out_of_bounds_labels=float("inf"),
        long_tail_classes=("rare-class", "", None),
    )

    tasks = create_dataset_governance_tasks(record, project_root=tmp_path)

    assert {task.source_metric for task in tasks} == {"bad_images", "long_tail_classes"}
    assert {task.dataset_key for task in tasks} == {"dataset"}
    assert {task.dataset_name for task in tasks} == {"dataset"}
    assert create_dataset_governance_tasks(record, project_root=tmp_path) == []
    assert len(list_dataset_governance_tasks(project_root=tmp_path, dataset_key="dataset")) == len(tasks)

    updated = update_dataset_governance_task(tasks[0].task_id, project_root=tmp_path, suggestion="checked")

    assert updated.suggestion == "checked"
    with pytest.raises(ValueError, match="task_id"):
        update_dataset_governance_task("", project_root=tmp_path)


def test_stability_sampling_coerces_bad_numeric_inputs(tmp_path):
    sample = record_stability_sample(project_root=tmp_path, app_started_at=ExplodingFloat(), fps="fast")

    assert sample.fps == 0.0
    assert sample.uptime_s >= 0.0
    assert len(list_stability_samples(project_root=tmp_path, limit="bad")) == 1
    assert len(list_stability_samples(project_root=tmp_path, limit="1")) == 1
    assert len(list_stability_samples(project_root=tmp_path, limit=0)) == 1


def test_storage_policy_and_cleanup_coerce_bad_numeric_inputs(tmp_path):
    policy = storage._set_ops_center_storage_policy_impl(
        project_root=tmp_path,
        retention_days="bad",
        archive_retention_days=float("inf"),
        hot_index_limit=0,
        note="edge input",
    )

    assert policy.retention_days == 30
    assert policy.archive_retention_days == 120
    assert policy.hot_index_limit == 20

    cleanup = storage._run_ops_center_history_cleanup_impl(
        project_root=tmp_path,
        archive_retention_days="bad",
        keep_latest="bad",
    )

    assert cleanup["archive_retention_days"] == 120
    assert Path(cleanup["markdown_path"]).is_file()
