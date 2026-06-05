from types import SimpleNamespace

from yolov8.utils import ops_governance_site_merge as merge_module
from yolov8.governance.ops_governance_site_merge import (
    apply_multi_site_three_way_merge,
    build_multi_site_three_way_diff,
    save_multi_site_baseline_template,
)


def test_multi_site_three_way_diff_phase2_supports_conflict_preview_and_partial_merge(monkeypatch, tmp_path):
    site_root = tmp_path / "site_a"
    site_root.mkdir(parents=True)
    writes = {"camera": {}, "rules": {}, "models": {}}
    phase = {"mode": "baseline"}

    def _read_models(root):
        if str(root) == str(tmp_path):
            if phase["mode"] == "baseline":
                return ("yolov8/weights/local.pt", "yolov8/weights/local.pt")
            return ("yolov8/weights/pending.pt", "yolov8/weights/pending.pt")
        return ("yolov8/weights/remote.pt", "yolov8/weights/remote.pt")

    def _list_camera_policies(**kwargs):
        project_root = str(kwargs.get("project_root"))
        if project_root == str(tmp_path):
            if phase["mode"] == "baseline":
                return [
                    SimpleNamespace(
                        camera_id="cam_01",
                        camera_label="一号机位",
                        source="baseline",
                        model_path="yolov8/weights/local.pt",
                        confidence=0.45,
                        roi="",
                        alert_rule="rule_a",
                        enabled=True,
                    ),
                    SimpleNamespace(
                        camera_id="cam_02",
                        camera_label="二号机位",
                        source="baseline",
                        model_path="yolov8/weights/local.pt",
                        confidence=0.50,
                        roi="",
                        alert_rule="rule_b",
                        enabled=True,
                    ),
                ]
            return [
                SimpleNamespace(
                    camera_id="cam_01",
                    camera_label="一号机位",
                    source="pending",
                    model_path="yolov8/weights/pending.pt",
                    confidence=0.60,
                    roi="zone_a",
                    alert_rule="rule_a",
                    enabled=True,
                ),
                SimpleNamespace(
                    camera_id="cam_03",
                    camera_label="三号机位",
                    source="pending",
                    model_path="yolov8/weights/pending.pt",
                    confidence=0.40,
                    roi="",
                    alert_rule="rule_c",
                    enabled=False,
                ),
            ]
        return [
            SimpleNamespace(
                camera_id="cam_01",
                camera_label="一号机位",
                source="current",
                model_path="yolov8/weights/remote.pt",
                confidence=0.30,
                roi="",
                alert_rule="rule_a",
                enabled=True,
            ),
        ]

    def _read_rules(root):
        if str(root) == str(tmp_path):
            if phase["mode"] == "baseline":
                return [{"id": "rule_a", "name": "高温", "level": "high", "enabled": True}]
            return [
                {"id": "rule_a", "name": "高温", "level": "low", "enabled": True},
                {"id": "rule_c", "name": "缺盖", "level": "medium", "enabled": False},
            ]
        return [{"id": "rule_a", "name": "高温", "level": "medium", "enabled": True}]

    monkeypatch.setattr(merge_module, "_read_site_default_models", _read_models)
    monkeypatch.setattr(merge_module, "list_camera_inference_policies", _list_camera_policies)
    monkeypatch.setattr(merge_module, "_read_alert_rules_for_site", _read_rules)
    monkeypatch.setattr(
        merge_module,
        "build_multi_site_sync_previews",
        lambda **kwargs: [
            SimpleNamespace(
                site_id="site_a",
                site_name="一号站点",
                project_root=str(site_root),
                target_model_path="yolov8/weights/remote.pt",
                target_camera_policy_count=1,
                target_alert_rule_count=1,
                model_diff=True,
                camera_policy_diff_count=2,
                alert_rule_diff_count=1,
            )
        ],
    )
    monkeypatch.setattr(
        merge_module,
        "list_multi_site_registry_sites",
        lambda **kwargs: [
            SimpleNamespace(site_id="site_a", site_name="一号站点", project_root=str(site_root), enabled=True)
        ],
    )
    monkeypatch.setattr(
        merge_module,
        "_write_site_default_models",
        lambda site_root_arg, inference_model, training_model: writes["models"].update(
            {str(site_root_arg): (inference_model, training_model)}
        ),
    )
    monkeypatch.setattr(
        merge_module,
        "_write_list_payload",
        lambda path, key, rows: writes["camera"].update({str(path): list(rows)}) if key == "policies" else None,
    )
    monkeypatch.setattr(
        merge_module,
        "_write_alert_rules_for_site",
        lambda site_root_arg, rows: writes["rules"].update({str(site_root_arg): list(rows)}),
    )

    template = save_multi_site_baseline_template(project_root=tmp_path, name="华东基线")
    phase["mode"] = "pending"
    diffs = build_multi_site_three_way_diff(project_root=tmp_path, template_id=template.template_id, target_site_ids=["site_a"])

    assert len(diffs) == 1
    assert diffs[0].camera_policy_diffs
    assert diffs[0].alert_rule_diffs
    assert "合并" in diffs[0].merge_suggestion or diffs[0].recommended_components

    records = apply_multi_site_three_way_merge(
        project_root=tmp_path,
        template_id=template.template_id,
        target_site_ids=["site_a"],
        merge_default_model=False,
        selected_camera_ids=["cam_01"],
        selected_rule_ids=["rule_a"],
    )
    assert records
    assert writes["camera"]
    assert writes["rules"]
    written_camera_rows = next(iter(writes["camera"].values()))
    assert any(str(item.get("camera_id", "")) == "cam_01" for item in written_camera_rows)
