from types import SimpleNamespace

from PySide6.QtWidgets import QWidget

from yolov8.gui.main_window.layout_manager import LayoutManager
from yolov8.gui.widgets.nav_bar import NavBar
from yolov8.gui.widgets import ops_config_approval_page as page_module


def test_ops_config_approval_page_filters_exports_and_registers(qtbot, monkeypatch, tmp_path):
    record = SimpleNamespace(
        approval_id="approval_001",
        impact_report_id="impact_001",
        updated_at="2026-04-23 17:00:00",
        change_type="camera_policy",
        target="cam_001",
        risk_level="高",
        status="待审批",
        preview_summary="预计影响摄像头 1 路。",
        execution_summary="",
        markdown_path=str(tmp_path / "approval.md"),
        decision_log=["创建审批单"],
    )
    (tmp_path / "approval.md").write_text("# 审批\n", encoding="utf-8")
    (tmp_path / "export.md").write_text("# 导出\n", encoding="utf-8")
    calls = {"query": 0, "export": 0}

    def fake_query(**kwargs):
        calls["query"] += 1
        assert "project_root" in kwargs
        return [record]

    def fake_export(**kwargs):
        calls["export"] += 1
        return {"record_count": 1, "markdown_path": str(tmp_path / "export.md")}

    monkeypatch.setattr(page_module, "query_ops_config_change_approvals", fake_query)
    monkeypatch.setattr(page_module, "export_ops_config_change_approvals", fake_export)

    page = page_module.OpsConfigApprovalPage(project_root=tmp_path)
    qtbot.addWidget(page)
    assert page._table.rowCount() == 1

    page._table.selectRow(0)
    assert "配置变更审批详情" in page._detail_text.toPlainText()
    page._export()
    assert calls["export"] == 1

    page_ids = [item[0] for _, _, items in NavBar._SECTIONS for item in items]
    assert "ops_governance_hub" in page_ids
    assert "ops_config_approval" not in page_ids

    container = QWidget()
    qtbot.addWidget(container)
    manager = LayoutManager(container)
    assert "ops_config_approval" not in manager._lazy_registry
    assert "ops_governance_hub" in manager._lazy_registry
    assert manager._resolve_page_alias("ops_config_approval") == (
        "ops_governance_hub",
        {"ops_governance_tab": "ops_config_approval"},
    )
