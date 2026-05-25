from types import SimpleNamespace

from PySide6.QtWidgets import QWidget

from yolov8.gui.main_window.layout_manager import LayoutManager
from yolov8.gui.widgets.nav_bar import NavBar
from yolov8.gui.widgets import ops_policy_delivery_center_page as page_module


def _template(**kwargs):
    return SimpleNamespace(
        template_id=kwargs.get("template_id", "tpl_huadong_high_risk"),
        name=kwargs.get("name", "华东高风险摘要"),
        delivery_scope=kwargs.get("delivery_scope", "site_group"),
        site_group=kwargs.get("site_group", "华东"),
        delivery_site_ids=kwargs.get("delivery_site_ids", ["site_a"]),
        delivery_site_names=kwargs.get("delivery_site_names", ["一号站点"]),
        delivery_message_types=kwargs.get("delivery_message_types", ["high_risk"]),
        enabled=kwargs.get("enabled", True),
        builtin=kwargs.get("builtin", False),
        note=kwargs.get("note", "只向华东站点组投递高风险摘要"),
    )


def test_ops_policy_delivery_center_page_renders_and_runs_actions(qtbot, monkeypatch, tmp_path):
    templates = [
        _template(),
        _template(
            template_id="builtin_all_overview",
            name="全部站点总览",
            delivery_scope="all",
            site_group="",
            delivery_site_ids=[],
            delivery_site_names=[],
            delivery_message_types=["overview"],
            builtin=True,
            note="系统预设模板",
        ),
    ]
    effects = [
        SimpleNamespace(
            template_id="tpl_huadong_high_risk",
            template_name="华东高风险摘要",
            delivered_7d=3,
            delivered_30d=9,
            converted_7d=1,
            converted_30d=2,
            read_30d=6,
            ignored_30d=4,
            pending_30d=1,
            last_delivered_at="2026-04-23 10:00:00",
            score=24.5,
            suggestion="已产生工单转化，建议保留并持续观察。",
        )
    ]
    conflicts = [
        SimpleNamespace(
            issue_id="conflict_001",
            severity="中",
            category="投递模板重复",
            target="华东高风险摘要",
            summary="存在重复投递模板。",
            suggestions=["禁用重复模板。"],
            related_ids=["tpl_huadong_high_risk"],
        )
    ]
    calls = {"copy": 0, "toggle": 0, "delete": 0, "drill": 0, "wizard": 0}

    def fake_query(**kwargs):
        keyword = kwargs.get("keyword", "")
        if keyword and keyword not in "华东高风险摘要":
            return []
        return templates

    def fake_copy(template_id, **kwargs):
        calls["copy"] += 1
        return _template(template_id=f"{template_id}_copy", name="华东高风险摘要 副本")

    def fake_toggle(template_id, **kwargs):
        calls["toggle"] += 1
        return _template(template_id=template_id, enabled=kwargs.get("enabled", True))

    def fake_delete(template_id, **kwargs):
        calls["delete"] += 1
        return True

    def fake_drill(**kwargs):
        calls["drill"] += 1
        path = tmp_path / "drill.md"
        path.write_text("# 一键巡检演练\n", encoding="utf-8")
        return SimpleNamespace(
            summary="预计投递消息 2 条，发现冲突 1 个。",
            expected_message_count=2,
            conflict_count=1,
            suggestions=["上线前先处理冲突。"],
            markdown_path=str(path),
        )

    def fake_wizard(**kwargs):
        calls["wizard"] += 1
        path = tmp_path / "wizard.md"
        path.write_text("# 现场交付向导\n", encoding="utf-8")
        return SimpleNamespace(
            score=85.0,
            grade="可交付",
            ready_steps=6,
            total_steps=7,
            suggestions=["执行最终演练。"],
            markdown_path=str(path),
        )

    monkeypatch.setattr(page_module, "list_multi_site_registry_groups", lambda **kwargs: ["华东"])
    monkeypatch.setattr(page_module, "query_ops_policy_digest_delivery_templates", fake_query)
    monkeypatch.setattr(page_module, "build_ops_policy_digest_template_effects", lambda **kwargs: effects)
    monkeypatch.setattr(page_module, "detect_ops_policy_conflicts", lambda **kwargs: conflicts)
    monkeypatch.setattr(page_module, "copy_ops_policy_digest_delivery_template", fake_copy)
    monkeypatch.setattr(page_module, "set_ops_policy_digest_delivery_template_enabled", fake_toggle)
    monkeypatch.setattr(page_module, "delete_ops_policy_digest_delivery_template", fake_delete)
    monkeypatch.setattr(page_module, "run_ops_policy_inspection_drill", fake_drill)
    monkeypatch.setattr(page_module, "run_field_delivery_wizard", fake_wizard)

    page = page_module.OpsPolicyDeliveryCenterPage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert page._template_table.rowCount() == 2
    assert page._effect_table.rowCount() == 1
    assert page._conflict_table.rowCount() == 1
    assert page._template_table.property("empty") is False
    assert page._effect_table.property("empty") is False
    assert page._conflict_table.property("empty") is False
    assert page._summary_lbl.text().startswith("模板 2 个")

    page._template_table.selectRow(0)
    page._copy_selected_template()
    page._toggle_selected_template()
    page._delete_selected_template()
    page._run_drill()
    assert "一键巡检演练" in page._detail_text.toPlainText()
    page._run_wizard()
    assert "现场交付向导" in page._detail_text.toPlainText()
    assert calls == {"copy": 1, "toggle": 1, "delete": 1, "drill": 1, "wizard": 1}


def test_ops_policy_delivery_center_is_registered_in_navigation(qtbot):
    page_ids = [item[0] for _, _, items in NavBar._SECTIONS for item in items]
    assert "ops_governance_hub" in page_ids
    assert "ops_policy_delivery_center" not in page_ids

    container = QWidget()
    qtbot.addWidget(container)
    manager = LayoutManager(container)
    assert "ops_policy_delivery_center" not in manager._lazy_registry
    assert "ops_governance_hub" in manager._lazy_registry
    assert manager._resolve_page_alias("ops_policy_delivery_center") == (
        "ops_governance_hub",
        {"ops_governance_tab": "ops_policy_delivery_center"},
    )


def test_ops_policy_delivery_center_marks_empty_tables(qtbot, monkeypatch, tmp_path):
    monkeypatch.setattr(page_module, "list_multi_site_registry_groups", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "query_ops_policy_digest_delivery_templates", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "build_ops_policy_digest_template_effects", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "detect_ops_policy_conflicts", lambda **kwargs: [])

    page = page_module.OpsPolicyDeliveryCenterPage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert page._template_table.rowCount() == 0
    assert page._template_table.property("empty") is True
    assert page._template_table.property("emptyTitle") == "暂无策略投递模板"
    assert "暂无策略投递模板" in page._template_table.statusTip()
    assert page._effect_table.property("empty") is True
    assert page._effect_table.property("emptyTitle") == "暂无投递效果"
    assert page._conflict_table.property("empty") is True
    assert page._conflict_table.property("emptyTitle") == "暂无规则冲突"
