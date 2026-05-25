from pathlib import Path
from types import SimpleNamespace

from yolov8.gui.widgets import multi_site_registry_page as page_module


def _site(site_root: Path) -> SimpleNamespace:
    return SimpleNamespace(
        site_id="site_a",
        site_name="一号站点",
        project_root=str(site_root),
        enabled=True,
        group_name="华东",
        note="产线 A",
    )


def _preview(site_root: Path) -> SimpleNamespace:
    return SimpleNamespace(
        site_id="site_a",
        site_name="一号站点",
        project_root=str(site_root),
        enabled=True,
        health_status="中风险",
        source_model_path="yolov8/weights/source.pt",
        target_model_path="yolov8/weights/target.pt",
        model_diff=True,
        source_camera_policy_count=2,
        target_camera_policy_count=2,
        camera_policy_diff_count=2,
        source_alert_rule_count=2,
        target_alert_rule_count=2,
        alert_rule_diff_count=2,
        sync_needed=True,
        last_synced_at="2026-04-25 18:20:00",
        suggestions=["默认模型存在差异", "建议先处理冲突项"],
    )


def _diff() -> SimpleNamespace:
    return SimpleNamespace(
        diff_id="diff_site_a",
        target_site_id="site_a",
        target_site_name="一号站点",
        current_vs_baseline_summary="默认模型 target.pt -> source.pt；摄像头策略 2 -> 2；告警规则 2 -> 2",
        pending_vs_baseline_summary="默认模型 staging.pt -> source.pt；摄像头策略 2 -> 2；告警规则 2 -> 2",
        pending_vs_current_summary="默认模型 staging.pt -> target.pt；摄像头策略 2 -> 2；告警规则 2 -> 2",
        merge_suggestion="存在冲突项，建议先预览冲突项，再按安全项逐项合并。",
        recommended_components=["default_model", "camera_policies", "alert_rules"],
        camera_policy_diffs=[
            {
                "item_id": "cam_safe",
                "label": "一号机位",
                "change_type": "变更",
                "baseline_summary": "confidence=0.45",
                "current_summary": "confidence=0.30",
                "pending_summary": "confidence=0.60",
                "recommended": True,
                "conflict": False,
            },
            {
                "item_id": "cam_conflict",
                "label": "二号机位",
                "change_type": "冲突",
                "baseline_summary": "rule=rule_a",
                "current_summary": "rule=rule_b",
                "pending_summary": "rule=rule_c",
                "recommended": False,
                "conflict": True,
            },
        ],
        alert_rule_diffs=[
            {
                "item_id": "rule_safe",
                "label": "高温",
                "change_type": "变更",
                "baseline_summary": "high",
                "current_summary": "medium",
                "pending_summary": "high",
                "recommended": True,
                "conflict": False,
            },
            {
                "item_id": "rule_conflict",
                "label": "缺盖",
                "change_type": "冲突",
                "baseline_summary": "enabled",
                "current_summary": "disabled",
                "pending_summary": "enabled+new",
                "recommended": False,
                "conflict": True,
            },
        ],
        conflict_items=["二号机位", "缺盖"],
        markdown_path="runs/ops_center/multi_site_three_way_diff/diff_site_a.md",
        json_path="runs/ops_center/multi_site_three_way_diff/diff_site_a.json",
    )


def test_multi_site_registry_page_phase2_supports_conflict_preview_and_partial_merge(qtbot, monkeypatch, tmp_path):
    site_root = tmp_path / "site_a"
    site_root.mkdir(parents=True)
    merge_calls = []
    notifications = []

    monkeypatch.setattr(page_module, "list_multi_site_registry_sites", lambda **kwargs: [_site(site_root)])
    monkeypatch.setattr(page_module, "save_multi_site_registry_sites", lambda rows, **kwargs: rows)
    monkeypatch.setattr(page_module, "register_multi_site_project", lambda *args, **kwargs: _site(site_root))
    monkeypatch.setattr(page_module, "build_multi_site_sync_previews", lambda **kwargs: [_preview(site_root)])
    monkeypatch.setattr(
        page_module,
        "build_multi_site_ops_overview",
        lambda **kwargs: [
            SimpleNamespace(
                site_id="site_a",
                site_name="一号站点",
                latest_model="yolov8/weights/source.pt",
                open_ticket_total=2,
                risk_level="中",
                risk_score=46.0,
            )
        ],
    )
    monkeypatch.setattr(page_module, "list_multi_site_sync_records", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "sync_multi_site_configuration", lambda **kwargs: [])
    monkeypatch.setattr(
        page_module,
        "list_multi_site_baseline_templates",
        lambda **kwargs: [
            SimpleNamespace(
                template_id="baseline_huadong",
                name="华东基线",
                default_model_path="yolov8/weights/source.pt",
                camera_policy_count=2,
                alert_rule_count=2,
                note="用于三方合并 smoke",
            )
        ],
    )
    monkeypatch.setattr(page_module, "list_multi_site_three_way_diffs", lambda **kwargs: [_diff()])
    monkeypatch.setattr(page_module, "save_multi_site_baseline_template", lambda **kwargs: SimpleNamespace(template_id="baseline_huadong", name="华东基线"))
    monkeypatch.setattr(page_module, "build_multi_site_three_way_diff", lambda **kwargs: [_diff()])
    monkeypatch.setattr(
        page_module,
        "apply_multi_site_three_way_merge",
        lambda **kwargs: (
            merge_calls.append(kwargs)
            or [
                SimpleNamespace(
                    target_site_id="site_a",
                    target_site_name="一号站点",
                    report_path="runs/ops_center/multi_site_sync_reports/merge_site_a.md",
                )
            ]
        ),
    )
    monkeypatch.setattr(
        page_module,
        "export_multi_site_sync_report",
        lambda **kwargs: SimpleNamespace(markdown_path="runs/ops_center/multi_site_sync_exports/report.md", target_count=1),
    )
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )

    page = page_module.MultiSiteRegistryPage(project_root=tmp_path)
    qtbot.addWidget(page)

    page._three_way_table.selectRow(0)
    page._refresh_detail_text()
    assert page._camera_diff_table.rowCount() == 2
    assert page._rule_diff_table.rowCount() == 2
    assert "冲突预览：二号机位、缺盖" in page._detail_text.toPlainText()

    page._select_safe_merge_items()
    assert page._selected_checked_ids(page._camera_diff_table) == ["cam_safe"]
    assert page._selected_checked_ids(page._rule_diff_table) == ["rule_safe"]

    page._apply_three_way_merge()

    assert merge_calls
    assert merge_calls[-1]["merge_default_model"] is True
    assert merge_calls[-1]["selected_camera_ids"] == ["cam_safe"]
    assert merge_calls[-1]["selected_rule_ids"] == ["rule_safe"]
    assert notifications[-1] == ("已按三方对比建议完成 1 个站点的配置合并", "OK")
