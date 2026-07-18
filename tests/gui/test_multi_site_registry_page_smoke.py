from pathlib import Path
from types import SimpleNamespace

from PySide6.QtWidgets import QWidget

from yolov8.gui.main_window.layout_manager import LayoutManager
from yolov8.gui.widgets import multi_site_registry_page as page_module
from yolov8.gui.widgets.nav_bar import NavBar


def _site(**kwargs):
    return SimpleNamespace(
        site_id=kwargs.get("site_id", "site_a"),
        site_name=kwargs.get("site_name", "一号站点"),
        project_root=kwargs.get("project_root", ""),
        enabled=kwargs.get("enabled", True),
        group_name=kwargs.get("group_name", "华东"),
        note=kwargs.get("note", ""),
    )


def _preview(**kwargs):
    return SimpleNamespace(
        site_id=kwargs.get("site_id", "site_a"),
        site_name=kwargs.get("site_name", "一号站点"),
        project_root=kwargs.get("project_root", ""),
        enabled=kwargs.get("enabled", True),
        health_status=kwargs.get("health_status", "中风险"),
        source_model_path=kwargs.get("source_model_path", "yolov8/weights/source.pt"),
        target_model_path=kwargs.get("target_model_path", "yolov8/weights/target.pt"),
        model_diff=kwargs.get("model_diff", True),
        source_camera_policy_count=kwargs.get("source_camera_policy_count", 1),
        target_camera_policy_count=kwargs.get("target_camera_policy_count", 1),
        camera_policy_diff_count=kwargs.get("camera_policy_diff_count", 2),
        source_alert_rule_count=kwargs.get("source_alert_rule_count", 1),
        target_alert_rule_count=kwargs.get("target_alert_rule_count", 1),
        alert_rule_diff_count=kwargs.get("alert_rule_diff_count", 1),
        sync_needed=kwargs.get("sync_needed", True),
        last_synced_at=kwargs.get("last_synced_at", "2026-04-21 10:00:00"),
        suggestions=kwargs.get("suggestions", ["默认模型存在差异", "建议统一告警规则"]),
    )


def _sync_record(**kwargs):
    return SimpleNamespace(
        sync_id=kwargs.get("sync_id", "sync_001"),
        created_at=kwargs.get("created_at", "2026-04-21 11:00:00"),
        source_site_id=kwargs.get("source_site_id", "local"),
        source_site_name=kwargs.get("source_site_name", "本站点"),
        source_project_root=kwargs.get("source_project_root", ""),
        target_site_id=kwargs.get("target_site_id", "site_a"),
        target_site_name=kwargs.get("target_site_name", "一号站点"),
        target_project_root=kwargs.get("target_project_root", ""),
        default_model_path=kwargs.get("default_model_path", "yolov8/weights/source.pt"),
        synced_default_model=kwargs.get("synced_default_model", True),
        synced_camera_policies=kwargs.get("synced_camera_policies", True),
        synced_alert_rules=kwargs.get("synced_alert_rules", True),
        camera_policy_count=kwargs.get("camera_policy_count", 2),
        alert_rule_count=kwargs.get("alert_rule_count", 1),
        checksum_sha256=kwargs.get("checksum_sha256", "abc123"),
        status=kwargs.get("status", "已完成"),
        note=kwargs.get("note", "测试同步"),
        report_path=kwargs.get("report_path", "runs/ops_center/multi_site_sync_reports/sync_001.md"),
    )


def _three_way_diff(**kwargs):
    return SimpleNamespace(
        diff_id=kwargs.get("diff_id", "diff_site_a"),
        target_site_id=kwargs.get("target_site_id", "site_a"),
        target_site_name=kwargs.get("target_site_name", "一号站点"),
        current_vs_baseline_summary=kwargs.get("current_vs_baseline_summary", "当前模型与基线存在差异"),
        pending_vs_baseline_summary=kwargs.get("pending_vs_baseline_summary", "待发布版本与基线一致"),
        pending_vs_current_summary=kwargs.get("pending_vs_current_summary", "待发布版本可覆盖当前差异"),
        merge_suggestion=kwargs.get("merge_suggestion", "建议按待发布版本合并。"),
        recommended_components=kwargs.get("recommended_components", ["default_model"]),
        camera_policy_diffs=kwargs.get("camera_policy_diffs", []),
        alert_rule_diffs=kwargs.get("alert_rule_diffs", []),
        conflict_items=kwargs.get("conflict_items", []),
    )


def _install_registry_dependencies(
    monkeypatch,
    tmp_path,
    *,
    sites=None,
    previews=None,
    sync_records=None,
    overview_items=None,
    baseline_templates=None,
    three_way_diffs=None,
    sync_result=None,
    export_result=None,
):
    site_root = tmp_path / "site_a"
    site_root.mkdir(parents=True, exist_ok=True)
    sites = list(sites) if sites is not None else [_site(project_root=str(site_root))]
    previews = list(previews) if previews is not None else [_preview(project_root=str(site_root))]
    sync_records = list(sync_records) if sync_records is not None else []
    overview_items = (
        list(overview_items)
        if overview_items is not None
        else [
            SimpleNamespace(
                site_id="site_a",
                site_name="一号站点",
                latest_model="yolov8/weights/source.pt",
                open_ticket_total=1,
                risk_level="中",
                risk_score=42.0,
            )
        ]
    )
    baseline_templates = list(baseline_templates) if baseline_templates is not None else []
    three_way_diffs = list(three_way_diffs) if three_way_diffs is not None else []
    sync_result = list(sync_result) if sync_result is not None else [_sync_record(target_project_root=str(site_root))]
    export_result = export_result or SimpleNamespace(
        markdown_path=str(tmp_path / "multi_site_report.md"),
        csv_path=str(tmp_path / "multi_site_report.csv"),
        json_path=str(tmp_path / "multi_site_report.json"),
        target_count=len(sites),
    )

    monkeypatch.setattr(page_module, "list_multi_site_registry_sites", lambda **_kwargs: list(sites))
    monkeypatch.setattr(page_module, "save_multi_site_registry_sites", lambda rows, **_kwargs: rows)
    monkeypatch.setattr(page_module, "register_multi_site_project", lambda *args, **_kwargs: sites[0])
    monkeypatch.setattr(page_module, "build_multi_site_sync_previews", lambda **_kwargs: list(previews))
    monkeypatch.setattr(page_module, "build_multi_site_ops_overview", lambda **_kwargs: list(overview_items))
    monkeypatch.setattr(page_module, "list_multi_site_sync_records", lambda **_kwargs: list(sync_records))
    monkeypatch.setattr(page_module, "sync_multi_site_configuration", lambda **_kwargs: list(sync_result))
    monkeypatch.setattr(page_module, "export_multi_site_sync_report", lambda **_kwargs: export_result)
    monkeypatch.setattr(page_module, "list_multi_site_baseline_templates", lambda **_kwargs: list(baseline_templates))
    monkeypatch.setattr(page_module, "list_multi_site_three_way_diffs", lambda **_kwargs: list(three_way_diffs))
    monkeypatch.setattr(
        page_module,
        "save_multi_site_baseline_template",
        lambda **_kwargs: SimpleNamespace(template_id="baseline_a", name="现场基线"),
    )
    monkeypatch.setattr(page_module, "build_multi_site_three_way_diff", lambda **_kwargs: list(three_way_diffs))
    monkeypatch.setattr(page_module, "apply_multi_site_three_way_merge", lambda **_kwargs: list(sync_result))


def test_multi_site_registry_page_manages_registry_and_sync(qtbot, monkeypatch, tmp_path):
    site_a_root = tmp_path / "site_a"
    site_b_root = tmp_path / "site_b"
    site_c_root = tmp_path / "site_c"
    for path in (site_a_root, site_b_root, site_c_root):
        path.mkdir(parents=True)

    state = {
        "sites": [
            _site(site_id="site_a", site_name="一号站点", project_root=str(site_a_root), enabled=True, group_name="华东", note="生产线 A"),
            _site(site_id="site_b", site_name="二号站点", project_root=str(site_b_root), enabled=True, group_name="华南", note="生产线 B"),
        ],
        "previews": [
            _preview(site_id="site_a", site_name="一号站点", project_root=str(site_a_root), health_status="低风险"),
            _preview(site_id="site_b", site_name="二号站点", project_root=str(site_b_root), health_status="高风险", camera_policy_diff_count=1),
        ],
        "sync_records": [
            _sync_record(target_site_id="site_a", target_site_name="一号站点", target_project_root=str(site_a_root)),
        ],
        "baseline_templates": [
            SimpleNamespace(
                template_id="baseline_huadong",
                name="华东基线",
                default_model_path="yolov8/weights/source.pt",
                camera_policy_count=2,
                alert_rule_count=1,
                note="默认基线模板",
            )
        ],
        "three_way_diffs": [
            SimpleNamespace(
                diff_id="diff_site_a",
                target_site_id="site_a",
                target_site_name="一号站点",
                current_vs_baseline_summary="默认模型 target.pt -> source.pt；摄像头策略数量 1 -> 2；告警规则数量 1 -> 1",
                pending_vs_baseline_summary="默认模型 source.pt -> source.pt；摄像头策略数量 2 -> 2；告警规则数量 1 -> 1",
                pending_vs_current_summary="默认模型 source.pt -> target.pt；摄像头策略数量 2 -> 1；告警规则数量 1 -> 1",
                merge_suggestion="建议按待发布版本合并默认模型和摄像头策略。",
                recommended_components=["default_model", "camera_policies"],
            )
        ],
    }

    def _list_sites(**kwargs):
        return list(state["sites"])

    def _save_sites(sites, **kwargs):
        converted = []
        for item in sites:
            if hasattr(item, "site_id"):
                converted.append(item)
            else:
                converted.append(_site(**item))
        state["sites"] = converted
        return list(state["sites"])

    def _register_site(site_name, site_root, **kwargs):
        new_site = _site(
            site_id="site_c",
            site_name=site_name,
            project_root=str(site_root),
            enabled=kwargs.get("enabled", True),
            group_name=kwargs.get("group_name", ""),
            note=kwargs.get("note", ""),
        )
        state["sites"].append(new_site)
        return new_site

    def _build_previews(**kwargs):
        selected = {str(item) for item in (kwargs.get("target_site_ids") or [])}
        if selected:
            return [item for item in state["previews"] if item.site_id in selected]
        return list(state["previews"])

    def _build_overview(**kwargs):
        return [
            SimpleNamespace(site_id="site_a", site_name="一号站点", latest_model="yolov8/weights/source.pt", open_ticket_total=1, risk_level="中", risk_score=42.0),
            SimpleNamespace(site_id="site_b", site_name="二号站点", latest_model="yolov8/weights/source.pt", open_ticket_total=3, risk_level="高", risk_score=78.0),
            SimpleNamespace(site_id="site_c", site_name="三号站点", latest_model="yolov8/weights/source.pt", open_ticket_total=0, risk_level="低", risk_score=16.0),
        ]

    sync_calls = []
    export_calls = []
    merge_calls = []

    def _sync_sites(**kwargs):
        sync_calls.append(kwargs)
        return [_sync_record(target_site_id="site_a", target_site_name="一号站点", target_project_root=str(site_a_root))]

    def _export_report(**kwargs):
        export_calls.append(kwargs)
        return SimpleNamespace(
            markdown_path="runs/ops_center/multi_site_sync_exports/report.md",
            csv_path="runs/ops_center/multi_site_sync_exports/report.csv",
            json_path="runs/ops_center/multi_site_sync_exports/report.json",
            target_count=1,
        )

    def _save_baseline(**kwargs):
        record = SimpleNamespace(
            template_id="baseline_saved",
            name=kwargs.get("name", "现场基线"),
            default_model_path="yolov8/weights/source.pt",
            camera_policy_count=2,
            alert_rule_count=1,
            note=kwargs.get("note", ""),
        )
        state["baseline_templates"] = [record, *state["baseline_templates"]]
        return record

    def _build_three_way(**kwargs):
        return list(state["three_way_diffs"])

    def _apply_merge(**kwargs):
        merge_calls.append(kwargs)
        return [_sync_record(target_site_id="site_a", target_site_name="一号站点", target_project_root=str(site_a_root))]

    notifications = []
    monkeypatch.setattr(page_module, "list_multi_site_registry_sites", _list_sites)
    monkeypatch.setattr(page_module, "save_multi_site_registry_sites", _save_sites)
    monkeypatch.setattr(page_module, "register_multi_site_project", _register_site)
    monkeypatch.setattr(page_module, "build_multi_site_sync_previews", _build_previews)
    monkeypatch.setattr(page_module, "build_multi_site_ops_overview", _build_overview)
    monkeypatch.setattr(page_module, "list_multi_site_sync_records", lambda **kwargs: list(state["sync_records"]))
    monkeypatch.setattr(page_module, "sync_multi_site_configuration", _sync_sites)
    monkeypatch.setattr(page_module, "export_multi_site_sync_report", _export_report)
    monkeypatch.setattr(page_module, "list_multi_site_baseline_templates", lambda **kwargs: list(state["baseline_templates"]))
    monkeypatch.setattr(page_module, "list_multi_site_three_way_diffs", lambda **kwargs: list(state["three_way_diffs"]))
    monkeypatch.setattr(page_module, "save_multi_site_baseline_template", _save_baseline)
    monkeypatch.setattr(page_module, "build_multi_site_three_way_diff", _build_three_way)
    monkeypatch.setattr(page_module, "apply_multi_site_three_way_merge", _apply_merge)
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )

    page = page_module.MultiSiteRegistryPage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert page._registry_table.rowCount() == 2
    assert page._preview_table.rowCount() == 2
    assert page._three_way_table.rowCount() == 1

    page._site_name_edit.setText("三号站点")
    page._site_path_edit.setText(str(site_c_root))
    page._site_note_edit.setText("西南现场")
    page._site_group_edit.setText("西南")
    page._add_site()

    assert page._registry_table.rowCount() == 3
    assert page._registry_table.item(2, 2).text() == "西南"
    assert notifications[-1][0].startswith("站点已加入注册表")

    page._registry_table.selectRow(0)
    page._toggle_selected_sites()
    assert page._registry_table.item(0, 4).text() == "停用"

    page._registry_table.selectRow(0)
    page._preview_selected_sites()
    page._sync_selected_sites()
    page._baseline_name_edit.setText("夜班基线")
    page._save_baseline_template()
    page._build_three_way_diff()
    page._three_way_table.selectRow(0)
    page._apply_three_way_merge()
    page._health_filter_combo.setCurrentIndex(page._health_filter_combo.findText("高风险站点"))
    page._export_sync_report()

    assert sync_calls
    assert sync_calls[-1]["target_site_ids"] == ["site_a"]
    assert page._preview_table.rowCount() == 1
    assert page._three_way_table.rowCount() == 0
    assert merge_calls
    assert merge_calls[-1]["target_site_ids"] == ["site_a"]
    assert export_calls
    assert export_calls[-1]["health_filter"] == "高风险站点"
    assert "基线模板" in page._detail_text.toPlainText()
    assert "三方对比" in page._detail_text.toPlainText()
    assert "当前健康筛选：高风险站点" in page._detail_text.toPlainText()
    messages = [item[0] for item in notifications]
    assert any(message.startswith("差异预览已刷新") for message in messages)
    assert any(message.startswith("多站点同步已完成") for message in messages)
    assert any(message.startswith("已保存站点配置基线") for message in messages)
    assert any(message.startswith("已按三方对比建议完成") for message in messages)
    assert messages[-1].startswith("多站点筛选报告已导出")


def test_multi_site_registry_page_registered_in_navigation_and_layout(qtbot):
    nav = NavBar()
    qtbot.addWidget(nav)
    assert "multi_site_ops_center" in nav._buttons
    assert "multi_site_registry" not in nav._buttons

    container = QWidget()
    qtbot.addWidget(container)
    manager = LayoutManager(container)
    assert "multi_site_registry" not in manager._lazy_registry
    assert "multi_site_ops_center" in manager._lazy_registry
    assert manager._resolve_page_alias("multi_site_registry") == (
        "multi_site_ops_center",
        {"multi_site_tab": "multi_site_registry"},
    )


def test_multi_site_registry_page_refresh_failure_reports_error(qtbot, monkeypatch, tmp_path):
    _install_registry_dependencies(monkeypatch, tmp_path)
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    page = page_module.MultiSiteRegistryPage(project_root=tmp_path)
    qtbot.addWidget(page)
    assert page._registry_table.rowCount() == 1

    def _raise_refresh_error(**_kwargs):
        raise RuntimeError("registry unavailable")

    monkeypatch.setattr(page_module, "list_multi_site_registry_sites", _raise_refresh_error)

    page._refresh_page()

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "刷新多站点中心失败" in page._status_lbl.text()
    assert "registry unavailable" in page._status_lbl.text()
    assert page._registry_table.rowCount() == 0
    assert page._preview_table.rowCount() == 0
    assert page._three_way_table.rowCount() == 0
    assert notifications[-1][1] == "ERROR"


def test_multi_site_registry_page_sync_failure_reports_error(qtbot, monkeypatch, tmp_path):
    _install_registry_dependencies(monkeypatch, tmp_path)
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    page = page_module.MultiSiteRegistryPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._registry_table.selectRow(0)

    def _raise_sync_error(**_kwargs):
        raise RuntimeError("sync refused")

    monkeypatch.setattr(page_module, "sync_multi_site_configuration", _raise_sync_error)

    page._sync_selected_sites()

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "同步多站点配置失败" in page._status_lbl.text()
    assert "sync refused" in page._status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_multi_site_registry_page_export_failure_reports_error(qtbot, monkeypatch, tmp_path):
    _install_registry_dependencies(monkeypatch, tmp_path)
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    page = page_module.MultiSiteRegistryPage(project_root=tmp_path)
    qtbot.addWidget(page)

    def _raise_export_error(**_kwargs):
        raise RuntimeError("export blocked")

    monkeypatch.setattr(page_module, "export_multi_site_sync_report", _raise_export_error)

    page._export_sync_report()

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "导出多站点筛选报告失败" in page._status_lbl.text()
    assert "export blocked" in page._status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_multi_site_registry_page_open_failure_reports_status(qtbot, monkeypatch, tmp_path):
    _install_registry_dependencies(monkeypatch, tmp_path)
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    page = page_module.MultiSiteRegistryPage(project_root=tmp_path)
    qtbot.addWidget(page)

    page._open_last_report()

    assert page._status_lbl.objectName() == "StatusWarningLabel"
    assert "暂无可打开的同步报告" in page._status_lbl.text()
    assert notifications[-1][1] == "WARN"


def test_multi_site_registry_page_preview_failure_reports_error(qtbot, monkeypatch, tmp_path):
    _install_registry_dependencies(monkeypatch, tmp_path)
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    page = page_module.MultiSiteRegistryPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._registry_table.selectRow(0)

    def _raise_preview_error(**_kwargs):
        raise RuntimeError("preview broken")

    monkeypatch.setattr(page_module, "build_multi_site_sync_previews", _raise_preview_error)

    page._preview_selected_sites()

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "生成多站点差异预览失败" in page._status_lbl.text()
    assert "preview broken" in page._status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_multi_site_registry_page_sync_all_failure_reports_error(qtbot, monkeypatch, tmp_path):
    _install_registry_dependencies(monkeypatch, tmp_path)
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    page = page_module.MultiSiteRegistryPage(project_root=tmp_path)
    qtbot.addWidget(page)

    def _raise_sync_error(**_kwargs):
        raise RuntimeError("sync all refused")

    monkeypatch.setattr(page_module, "sync_multi_site_configuration", _raise_sync_error)

    page._sync_all_sites()

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "同步全部站点配置失败" in page._status_lbl.text()
    assert "sync all refused" in page._status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_multi_site_registry_page_save_baseline_failure_reports_error(qtbot, monkeypatch, tmp_path):
    _install_registry_dependencies(monkeypatch, tmp_path)
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    page = page_module.MultiSiteRegistryPage(project_root=tmp_path)
    qtbot.addWidget(page)

    def _raise_save_error(**_kwargs):
        raise RuntimeError("baseline denied")

    monkeypatch.setattr(page_module, "save_multi_site_baseline_template", _raise_save_error)

    page._save_baseline_template()

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "保存基线模板失败" in page._status_lbl.text()
    assert "baseline denied" in page._status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_multi_site_registry_page_three_way_failure_reports_error(qtbot, monkeypatch, tmp_path):
    _install_registry_dependencies(monkeypatch, tmp_path)
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    page = page_module.MultiSiteRegistryPage(project_root=tmp_path)
    qtbot.addWidget(page)

    def _raise_three_way_error(**_kwargs):
        raise RuntimeError("diff service down")

    monkeypatch.setattr(page_module, "build_multi_site_three_way_diff", _raise_three_way_error)

    page._build_three_way_diff()

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "生成三方对比失败" in page._status_lbl.text()
    assert "diff service down" in page._status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_multi_site_registry_page_merge_failure_reports_error(qtbot, monkeypatch, tmp_path):
    _install_registry_dependencies(monkeypatch, tmp_path, three_way_diffs=[_three_way_diff()])
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    page = page_module.MultiSiteRegistryPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._three_way_table.selectRow(0)

    def _raise_merge_error(**_kwargs):
        raise RuntimeError("merge conflict persisted")

    monkeypatch.setattr(page_module, "apply_multi_site_three_way_merge", _raise_merge_error)

    page._apply_three_way_merge()

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "三方对比合并失败" in page._status_lbl.text()
    assert "merge conflict persisted" in page._status_lbl.text()
    assert notifications[-1][1] == "ERROR"
