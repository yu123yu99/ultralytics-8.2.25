from datetime import datetime, timedelta
from pathlib import Path

from yolov8.utils.ops_feature_hub import (
    build_ops_asset_lifecycle_snapshot,
    build_ops_root_cause_graph,
    create_alert_ticket,
    create_ops_config_change_approval_from_impact,
    dispatch_ops_report_subscriptions,
    execute_ops_governance_safety_action,
    generate_ops_capacity_forecast,
    generate_ops_config_approval_sla_reminders,
    list_ops_asset_lifecycle_records,
    list_ops_capacity_forecasts,
    list_ops_governance_safety_executions,
    list_ops_inbox_messages,
    list_ops_knowledge_articles,
    list_ops_report_distributions,
    list_ops_report_subscriptions,
    list_ops_root_cause_graphs,
    preview_ops_governance_safety_action,
    record_ops_ledger_slow_query,
    refresh_ops_knowledge_base,
    resolve_ops_knowledge_for_issue,
    run_ops_governance_inspection_once,
    run_ops_ledger_incremental_sync,
    save_camera_inference_policy,
    save_ops_report_subscription,
    search_ops_knowledge_base,
)


def test_safety_valve_knowledge_root_cause_and_reports(tmp_path):
    create_alert_ticket(
        {
            "id": "phase15_alert_001",
            "rule_name": "安全帽检测",
            "camera_id": "cam_phase15",
            "matched_classes": "安全帽",
            "matched_count": 2,
        },
        project_root=tmp_path,
        note="根因图测试",
    )
    run_ops_ledger_incremental_sync(project_root=tmp_path, reason="phase15 基线", force=True)
    record_ops_ledger_slow_query(project_root=tmp_path, query="安全帽", duration_ms=420, result_count=1, threshold_ms=300)

    save_camera_inference_policy(
        "cam_phase15",
        "根因摄像头",
        model_path=tmp_path / "missing.pt",
        enabled=True,
        project_root=tmp_path,
    )
    create_ops_config_change_approval_from_impact(project_root=tmp_path, change_type="camera_policy", target="cam_phase15")
    generate_ops_config_approval_sla_reminders(project_root=tmp_path, now=datetime.now() + timedelta(days=3))

    preview = preview_ops_governance_safety_action("quick_fix_auto", project_root=tmp_path, target="cam_phase15")
    assert preview.requires_confirmation
    waiting = execute_ops_governance_safety_action("quick_fix_auto", project_root=tmp_path, preview_id=preview.preview_id, confirmed=False)
    assert waiting.status == "等待人工确认"
    executed = execute_ops_governance_safety_action("governance_inspection", project_root=tmp_path, confirmed=True)
    assert executed.status == "已完成"
    assert list_ops_governance_safety_executions(project_root=tmp_path)

    articles = refresh_ops_knowledge_base(project_root=tmp_path)
    assert articles
    assert search_ops_knowledge_base("SQLite", project_root=tmp_path)
    assert resolve_ops_knowledge_for_issue("摄像头模型缺失", project_root=tmp_path) is not None
    assert list_ops_knowledge_articles(project_root=tmp_path)

    graph = build_ops_root_cause_graph(project_root=tmp_path, keyword="安全帽", days=30)
    assert graph.nodes
    assert Path(graph.markdown_path).is_file()
    assert list_ops_root_cause_graphs(project_root=tmp_path)

    run_ops_governance_inspection_once(project_root=tmp_path, deliver_to_inbox=False, reason="报告订阅测试")
    subscription = save_ops_report_subscription(
        "治理日报订阅",
        project_root=tmp_path,
        report_types=["治理日报"],
        site_group="华东一区",
        risk_level="高",
    )
    assert list_ops_report_subscriptions(project_root=tmp_path)[0].subscription_id == subscription.subscription_id
    distributions = dispatch_ops_report_subscriptions(project_root=tmp_path, report_type="治理日报")
    assert distributions
    assert list_ops_report_distributions(project_root=tmp_path)
    inbox = list_ops_inbox_messages(project_root=tmp_path, source_type="报告分发", auto_sync=True)
    assert inbox


def test_capacity_forecast_and_asset_lifecycle(tmp_path):
    ops_file = tmp_path / "runs" / "ops_center" / "sample" / "event.json"
    ops_file.parent.mkdir(parents=True, exist_ok=True)
    ops_file.write_text('{"events":[{"title":"容量预测测试"}]}', encoding="utf-8")
    save_camera_inference_policy(
        "cam_asset",
        "资产摄像头",
        model_path="yolov8/weights/best.pt",
        enabled=True,
        project_root=tmp_path,
    )

    forecast = generate_ops_capacity_forecast(project_root=tmp_path, days=7)
    assert forecast.total_bytes > 0
    assert Path(forecast.markdown_path).is_file()
    assert list_ops_capacity_forecasts(project_root=tmp_path)

    assets = build_ops_asset_lifecycle_snapshot(project_root=tmp_path)
    assert any(item.asset_type == "摄像头" for item in assets)
    assert list_ops_asset_lifecycle_records(project_root=tmp_path, asset_type="摄像头")
