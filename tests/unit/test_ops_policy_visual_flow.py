from dataclasses import asdict

from yolov8.utils.ops_feature_hub import OpsPolicyRule, _write_list_payload
from yolov8.utils.ops_policy_storage import _policy_path
from yolov8.utils.ops_policy_visual import build_ops_policy_flow_snapshot


def test_build_ops_policy_flow_snapshot_returns_visual_nodes(tmp_path):
    saved = OpsPolicyRule(
        rule_id="ops_policy_visual_rule",
        name="高风险站点自动编排",
        description="测试策略流程图",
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
        note="用于流程图测试",
    )
    _write_list_payload(_policy_path(tmp_path), "rules", [asdict(saved)])

    snapshot = build_ops_policy_flow_snapshot(project_root=tmp_path, rule_id=saved.rule_id)

    assert snapshot.rule_id == saved.rule_id
    assert snapshot.rule_name == "高风险站点自动编排"
    assert len(snapshot.nodes) == 5
    assert [node.stage for node in snapshot.nodes] == ["信号采集", "规则判断", "动作编排", "审批联动", "回滚复盘"]
    assert snapshot.summary.startswith("策略“高风险站点自动编排”")
    assert snapshot.suggestions
