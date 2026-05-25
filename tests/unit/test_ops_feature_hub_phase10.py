from datetime import datetime, timedelta

import pytest

from yolov8.utils.ops_feature_hub import (
    MultiSiteRegistrySite,
    OpsPolicyRule,
    build_ops_policy_digest_template_effects,
    copy_ops_policy_digest_delivery_template,
    delete_ops_policy_digest_delivery_template,
    detect_ops_policy_conflicts,
    generate_ops_policy_hit_digest_report,
    list_ops_inbox_messages,
    list_ops_policy_digest_delivery_templates,
    query_ops_policy_digest_delivery_templates,
    run_field_delivery_wizard,
    run_ops_policy_inspection_drill,
    save_camera_inference_policy,
    save_multi_site_registry_sites,
    save_ops_policy_digest_delivery_template,
    save_ops_policy_digest_schedule,
    save_ops_policy_rules,
    save_ops_policy_schedule,
    set_ops_policy_digest_delivery_template_enabled,
    update_ops_inbox_message,
)


def test_policy_digest_template_management_supports_query_copy_disable_delete(tmp_path):
    save_multi_site_registry_sites(
        [
            MultiSiteRegistrySite(
                site_id="site_a",
                site_name="一号站点",
                project_root=str(tmp_path),
                group_name="华东",
            )
        ],
        project_root=tmp_path,
    )
    template = save_ops_policy_digest_delivery_template(
        project_root=tmp_path,
        template_id="huadong_high_risk",
        name="华东高风险模板",
        delivery_scope="site_group",
        site_group="华东",
        delivery_message_types=["high_risk"],
        note="仅投递华东高风险摘要",
    )

    queried = query_ops_policy_digest_delivery_templates(project_root=tmp_path, keyword="华东", site_group="华东")
    assert [item.template_id for item in queried if item.template_id == template.template_id]

    copied = copy_ops_policy_digest_delivery_template(template.template_id, project_root=tmp_path)
    assert copied.template_id != template.template_id
    assert copied.name.endswith("副本")

    disabled = set_ops_policy_digest_delivery_template_enabled(template.template_id, project_root=tmp_path, enabled=False)
    assert disabled.enabled is False
    enabled_ids = {
        item.template_id
        for item in list_ops_policy_digest_delivery_templates(project_root=tmp_path, include_builtin=False)
    }
    assert template.template_id not in enabled_ids

    assert delete_ops_policy_digest_delivery_template(copied.template_id, project_root=tmp_path) is True
    with pytest.raises(ValueError):
        delete_ops_policy_digest_delivery_template("builtin_all_overview", project_root=tmp_path)


def test_policy_digest_template_effects_count_delivery_and_ticket_conversion(tmp_path):
    template = save_ops_policy_digest_delivery_template(
        project_root=tmp_path,
        template_id="all_overview_custom",
        name="全部站点总览模板",
        delivery_scope="all",
        delivery_message_types=["overview"],
    )
    generate_ops_policy_hit_digest_report(
        project_root=tmp_path,
        period_type="daily",
        anchor_time=datetime.now(),
        auto_delivered=True,
        delivery_template_id=template.template_id,
    )
    messages = list_ops_inbox_messages(project_root=tmp_path, source_type="策略命中报告", auto_sync=True)
    assert messages
    update_ops_inbox_message(
        messages[0].message_id,
        project_root=tmp_path,
        status="已转工单",
        converted_ticket_id="ticket_001",
    )

    effects = build_ops_policy_digest_template_effects(project_root=tmp_path)
    effect = next(item for item in effects if item.template_id == template.template_id)
    assert effect.delivered_30d >= 1
    assert effect.converted_30d >= 1
    assert "工单" in effect.suggestion


def test_policy_conflicts_drill_and_field_delivery_wizard(tmp_path):
    save_multi_site_registry_sites(
        [
            MultiSiteRegistrySite(
                site_id="site_a",
                site_name="一号站点",
                project_root=str(tmp_path),
                enabled=True,
                group_name="华东",
                note="[策略编排暂停同步]2026-04-23：测试暂停",
            )
        ],
        project_root=tmp_path,
    )
    save_camera_inference_policy(
        "cam_001",
        "一号摄像头",
        confidence=0.05,
        alert_rule="",
        enabled=True,
        project_root=tmp_path,
    )
    save_ops_policy_rules(
        [
            OpsPolicyRule(
                rule_id="rule_a",
                name="高风险巡检一",
                signal_sources=["收件箱"],
                actions=["生成巡检任务"],
                created_at="2026-04-23 10:00:00",
                updated_at="2026-04-23 10:00:00",
            ),
            OpsPolicyRule(
                rule_id="rule_b",
                name="高风险巡检二",
                signal_sources=["收件箱"],
                actions=["生成巡检任务"],
                created_at="2026-04-23 10:01:00",
                updated_at="2026-04-23 10:01:00",
            ),
        ],
        project_root=tmp_path,
    )
    save_ops_policy_schedule(
        project_root=tmp_path,
        schedule_id="ops_policy_schedule_due",
        interval_minutes=30,
        now=datetime.now() - timedelta(hours=1),
    )
    save_ops_policy_digest_schedule(
        project_root=tmp_path,
        schedule_id="ops_policy_digest_due",
        period_type="daily",
        hour=8,
        minute=0,
        delivery_message_types=["overview", "high_risk"],
        now=datetime.now() - timedelta(days=1),
    )

    issues = detect_ops_policy_conflicts(project_root=tmp_path)
    categories = {item.category for item in issues}
    assert "策略重复触发" in categories
    assert "同步暂停未闭环" in categories
    assert "摄像头策略缺少告警规则" in categories

    drill = run_ops_policy_inspection_drill(project_root=tmp_path)
    assert drill.schedule_count >= 1
    assert drill.conflict_count == len(issues)
    assert drill.markdown_path.endswith(".md")

    weights_dir = tmp_path / "yolov8" / "weights"
    weights_dir.mkdir(parents=True)
    (weights_dir / "last.pt").write_bytes(b"fake model")
    wizard = run_field_delivery_wizard(project_root=tmp_path)
    assert wizard.total_steps >= 6
    assert wizard.markdown_path.endswith(".md")
    assert any(item["步骤"] == "模型库准备" for item in wizard.steps)
