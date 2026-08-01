from datetime import datetime
from pathlib import Path

from yolov8.utils import ops_asset as ops_asset_module
from yolov8.utils.ops_feature_hub import (
    build_ops_asset_lifecycle_snapshot,
    compare_dataset_augmentation_preset,
    compare_ops_asset_lifecycle_snapshots,
    list_dataset_augmentation_presets,
    list_ops_asset_lifecycle_diffs,
    list_ops_capacity_followups,
    list_ops_inbox_messages,
    list_ops_report_receipts,
    list_ops_root_cause_investigations,
    mark_ops_report_receipt_read,
    remind_ops_report_receipt,
    review_ops_root_cause_investigation,
    run_ops_capacity_followups,
    run_ops_governance_inspection_once,
    save_camera_inference_policy,
    save_dataset_augmentation_preset,
    save_ops_root_cause_investigation,
    signoff_ops_report_receipt,
    sync_ops_report_receipts,
)


class _FrozenDatetime:
    @classmethod
    def now(cls):
        return datetime(2026, 7, 30, 20, 5, 16, 453367)


def test_dataset_augmentation_presets_and_investigations(tmp_path):
    preset = save_dataset_augmentation_preset(
        "夜间巡检增强",
        project_root=tmp_path,
        task_type="detect",
        strategies={"flip_h": True, "rotate": True, "noise": True},
        num_per_image=4,
        copy_original=False,
        note="phase16",
    )

    presets = list_dataset_augmentation_presets(project_root=tmp_path, task_type="detect")
    assert presets and presets[0].preset_id == preset.preset_id

    comparison = compare_dataset_augmentation_preset(
        preset.preset_id,
        project_root=tmp_path,
        current_strategies={"flip_h": True, "rotate": False, "noise": True, "blur": True},
        current_num_per_image=2,
        current_copy_original=True,
    )
    assert "rotate" in comparison.enabled_only_in_preset
    assert "blur" in comparison.enabled_only_in_current
    assert comparison.changed_values

    investigation = save_ops_root_cause_investigation(
        "发布后告警上升调查",
        project_root=tmp_path,
        keyword="告警上升",
        note="先保存调查单",
    )
    reviewed = review_ops_root_cause_investigation(
        investigation.investigation_id,
        project_root=tmp_path,
        conclusion="确认与模型切换有关",
        note="已完成复盘",
        status="已复盘",
    )
    records = list_ops_root_cause_investigations(project_root=tmp_path)
    assert reviewed.status == "已复盘"
    assert records and records[0].investigation_id == investigation.investigation_id
    assert Path(reviewed.markdown_path).is_file()


def test_report_receipts_capacity_followups_and_asset_diff(tmp_path, monkeypatch):
    monkeypatch.setattr(ops_asset_module, "datetime", _FrozenDatetime)
    run_ops_governance_inspection_once(project_root=tmp_path, deliver_to_inbox=False, reason="phase16 receipt")
    receipts = sync_ops_report_receipts(project_root=tmp_path)
    assert receipts

    read_record = mark_ops_report_receipt_read(receipts[0].receipt_id, project_root=tmp_path)
    signed_record = signoff_ops_report_receipt(
        receipts[0].receipt_id,
        project_root=tmp_path,
        signed_by="测试人",
        note="现场已确认",
    )
    reminded_record = remind_ops_report_receipt(receipts[0].receipt_id, project_root=tmp_path, note="再次提醒")
    listed_receipts = list_ops_report_receipts(project_root=tmp_path)
    assert read_record.read_count >= 1
    assert signed_record.signoff_status == "已签收"
    assert reminded_record.reminder_count >= 1
    assert listed_receipts

    ops_file = tmp_path / "runs" / "ops_center" / "governance" / "sample.json"
    ops_file.parent.mkdir(parents=True, exist_ok=True)
    ops_file.write_text('{"events":[{"title":"phase16 capacity"}]}', encoding="utf-8")
    followups = run_ops_capacity_followups(project_root=tmp_path, days=7)
    assert followups
    assert list_ops_capacity_followups(project_root=tmp_path)

    save_camera_inference_policy(
        "cam_phase16",
        "一期摄像头",
        model_path="yolov8/weights/model_a.pt",
        enabled=True,
        project_root=tmp_path,
    )
    build_ops_asset_lifecycle_snapshot(project_root=tmp_path)
    save_camera_inference_policy(
        "cam_phase16",
        "一期摄像头",
        model_path="yolov8/weights/model_b.pt",
        enabled=False,
        project_root=tmp_path,
    )
    build_ops_asset_lifecycle_snapshot(project_root=tmp_path)
    diff = compare_ops_asset_lifecycle_snapshots(project_root=tmp_path)
    assert diff.changed_count >= 1
    assert list_ops_asset_lifecycle_diffs(project_root=tmp_path)
    assert Path(diff.markdown_path).is_file()

    inbox_receipts = list_ops_inbox_messages(project_root=tmp_path, source_type="报告回执", auto_sync=True)
    inbox_capacity = list_ops_inbox_messages(project_root=tmp_path, source_type="容量联动", auto_sync=True)
    assert inbox_receipts
    assert inbox_capacity
