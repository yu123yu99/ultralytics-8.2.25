from types import SimpleNamespace

from yolov8.governance.ops_governance import (
    apply_multi_site_three_way_merge,
    build_multi_site_three_way_diff,
    list_multi_site_baseline_templates,
    save_multi_site_baseline_template,
)
from yolov8.utils import ops_governance_site_merge as merge_module


def test_multi_site_three_way_diff_and_merge(monkeypatch, tmp_path):
    monkeypatch.setattr(merge_module, "_read_site_default_models", lambda root: ("yolov8/weights/local.pt", "yolov8/weights/local.pt"))
    monkeypatch.setattr(merge_module, "list_camera_inference_policies", lambda **kwargs: [SimpleNamespace(camera_id="cam_01")])
    monkeypatch.setattr(merge_module, "_read_alert_rules_for_site", lambda root: [{"id": "rule_a"}])
    monkeypatch.setattr(
        merge_module,
        "build_multi_site_sync_previews",
        lambda **kwargs: [
            SimpleNamespace(
                site_id="site_a",
                site_name="一号站点",
                target_model_path="yolov8/weights/remote.pt",
                target_camera_policy_count=2,
                target_alert_rule_count=3,
                model_diff=True,
                camera_policy_diff_count=1,
                alert_rule_diff_count=2,
            )
        ],
    )
    sync_calls = []
    monkeypatch.setattr(
        merge_module,
        "sync_multi_site_configuration",
        lambda **kwargs: sync_calls.append(kwargs) or [
            SimpleNamespace(report_path="runs/ops_center/multi_site_sync_reports/sync_a.md", target_site_id="site_a")
        ],
    )

    template = save_multi_site_baseline_template(project_root=tmp_path, name="华东基线")
    assert list_multi_site_baseline_templates(project_root=tmp_path)[0].template_id == template.template_id

    diffs = build_multi_site_three_way_diff(project_root=tmp_path, template_id=template.template_id, target_site_ids=["site_a"])
    assert len(diffs) == 1
    assert diffs[0].target_site_id == "site_a"
    assert "默认模型" in diffs[0].current_vs_baseline_summary
    assert diffs[0].recommended_components

    records = apply_multi_site_three_way_merge(project_root=tmp_path, template_id=template.template_id, target_site_ids=["site_a"])
    assert records
    assert sync_calls
    assert sync_calls[0]["target_site_ids"] == ["site_a"]
