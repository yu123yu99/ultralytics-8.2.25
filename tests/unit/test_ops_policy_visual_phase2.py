from dataclasses import asdict

from yolov8.utils.ops_feature_hub import OpsPolicyRule, _write_list_payload
from yolov8.utils.ops_policy_storage import _policy_path
from yolov8.utils.ops_policy_visual import (
    build_ops_policy_flow_snapshot,
    list_ops_policy_flow_templates,
    save_ops_policy_flow_template,
)


def test_ops_policy_flow_template_reorders_and_disables_nodes(tmp_path):
    rule = OpsPolicyRule(
        rule_id="ops_policy_visual_phase2",
        name="高风险站点自动编排",
        description="用于流程模板测试",
        enabled=True,
        min_signal_count=2,
        signal_sources=["收件箱", "健康预测"],
        min_priority=2,
        health_consecutive=2,
        batch_failed_threshold=1,
        observation_keywords=["高风险", "回滚"],
        actions=["生成巡检任务", "暂停站点同步"],
        cooldown_minutes=30,
        created_at="2026-04-25 16:00:00",
        updated_at="2026-04-25 16:00:00",
        note="用于流程模板测试",
    )
    _write_list_payload(_policy_path(tmp_path), "rules", [asdict(rule)])

    template = save_ops_policy_flow_template(
        project_root=tmp_path,
        rule_id=rule.rule_id,
        rule_name=rule.name,
        name="夜班编排模板",
        node_states=[
            {"node_id": "actions", "order": 0, "enabled": True},
            {"node_id": "signals", "order": 1, "enabled": True},
            {"node_id": "approval", "order": 2, "enabled": False},
            {"node_id": "gates", "order": 3, "enabled": True},
            {"node_id": "rollback", "order": 4, "enabled": True},
        ],
        note="测试模板",
    )

    templates = list_ops_policy_flow_templates(project_root=tmp_path, rule_id=rule.rule_id)
    assert templates
    assert templates[0].template_id == template.template_id

    snapshot = build_ops_policy_flow_snapshot(
        project_root=tmp_path,
        rule_id=rule.rule_id,
        template_id=template.template_id,
    )

    assert [node.node_id for node in snapshot.nodes][:3] == ["actions", "signals", "approval"]
    disabled_node = next(node for node in snapshot.nodes if node.node_id == "approval")
    assert disabled_node.enabled is False
    assert disabled_node.status == "已停用"
