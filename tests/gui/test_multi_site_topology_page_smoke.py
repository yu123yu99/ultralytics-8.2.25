from types import SimpleNamespace

from PySide6.QtWidgets import QWidget

from yolov8.gui.main_window.layout_manager import LayoutManager
from yolov8.gui.widgets import multi_site_topology_page as page_module
from yolov8.gui.widgets.nav_bar import NavBar


def _topology_snapshot(tmp_path, **kwargs):
    return SimpleNamespace(
        snapshot_id=kwargs.get("snapshot_id", "topology_001"),
        generated_at=kwargs.get("generated_at", "2026-04-22 10:00:00"),
        site_count=kwargs.get("site_count", 1),
        group_count=kwargs.get("group_count", 1),
        camera_total=kwargs.get("camera_total", 1),
        high_risk_count=kwargs.get("high_risk_count", 0),
        markdown_path=str(kwargs.get("markdown_path", tmp_path / "topology.md")),
        json_path=str(kwargs.get("json_path", tmp_path / "topology.json")),
        nodes=kwargs.get(
            "nodes",
            [
                SimpleNamespace(
                    node_id="group_a",
                    label="group-a",
                    node_type="区域",
                    group_name="group-a",
                    status="正常",
                    risk_score=18.0,
                    camera_total=1,
                    open_ticket_total=0,
                    x=80,
                    y=70,
                ),
                SimpleNamespace(
                    node_id="site_a",
                    label="site-a",
                    node_type="站点",
                    group_name="group-a",
                    status="低",
                    risk_score=18.0,
                    camera_total=1,
                    open_ticket_total=0,
                    model_path="yolov8/weights/site_best.pt",
                    x=120,
                    y=180,
                ),
            ],
        ),
        edges=kwargs.get("edges", [SimpleNamespace(source_id="group_a", target_id="site_a", relation="包含", status="低")]),
    )


def test_multi_site_topology_page_renders_snapshot_filters_and_jumps(qtbot, monkeypatch, tmp_path):
    monkeypatch.setattr(
        page_module,
        "build_multi_site_topology_snapshot",
        lambda **kwargs: SimpleNamespace(
            snapshot_id="topology_001",
            generated_at="2026-04-22 10:00:00",
            site_count=2,
            group_count=1,
            camera_total=3,
            high_risk_count=1,
            markdown_path=str(tmp_path / "topology.md"),
            json_path=str(tmp_path / "topology.json"),
            nodes=[
                SimpleNamespace(node_id="group_a", label="华东", node_type="区域", group_name="华东", status="正常", risk_score=52.0, camera_total=3, open_ticket_total=1, x=80, y=70),
                SimpleNamespace(node_id="site_a", label="一号站点", node_type="站点", group_name="华东", status="高", risk_score=82.0, camera_total=2, open_ticket_total=1, model_path="weights/high.pt", x=120, y=180),
                SimpleNamespace(node_id="site_b", label="二号站点", node_type="站点", group_name="华东", status="低", risk_score=20.0, camera_total=1, open_ticket_total=0, model_path="weights/low.pt", x=340, y=180),
            ],
            edges=[
                SimpleNamespace(source_id="group_a", target_id="site_a", relation="包含", status="高"),
                SimpleNamespace(source_id="group_a", target_id="site_b", relation="包含", status="低"),
            ],
        ),
    )
    monkeypatch.setattr(page_module.ToastNotification, "show_message", staticmethod(lambda *args, **kwargs: None))

    page = page_module.MultiSiteTopologyPage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert "站点 2 个" in page._summary_lbl.text()
    assert page._site_table.rowCount() == 3

    page._risk_combo.setCurrentIndex(page._risk_combo.findData("high"))
    assert page._site_table.rowCount() == 2

    page._on_canvas_node_clicked("site_a")
    assert "一号站点" in page._detail_text.toPlainText()

    switched = []
    monkeypatch.setattr(page, "_switch_page", lambda page_id, context=None: switched.append((page_id, context)) or True)
    page._jump_ticket_center()
    assert switched[-1][0] == "ops_closed_loop"
    assert switched[-1][1]["site_id"] == "a"

    page._deep_jump_combo.setCurrentIndex(page._deep_jump_combo.findData("model_library"))
    page._jump_deep_context_page()
    assert switched[-1][0] == "model_library"
    assert switched[-1][1]["model_path"] == "weights/high.pt"

    page._deep_jump_combo.setCurrentIndex(page._deep_jump_combo.findData("validate"))
    page._jump_deep_context_page()
    assert switched[-1][0] == "validate"
    assert switched[-1][1]["preferred_path"] == "weights/high.pt"


def test_multi_site_topology_page_registered_in_navigation_and_layout(qtbot):
    nav = NavBar()
    qtbot.addWidget(nav)
    assert "multi_site_ops_center" in nav._buttons
    assert "multi_site_topology" not in nav._buttons

    container = QWidget()
    qtbot.addWidget(container)
    manager = LayoutManager(container)
    assert "multi_site_topology" not in manager._lazy_registry
    assert "multi_site_ops_center" in manager._lazy_registry
    assert manager._resolve_page_alias("multi_site_topology") == (
        "multi_site_ops_center",
        {"multi_site_tab": "multi_site_topology"},
    )


def test_multi_site_topology_page_support_matrix_visible(qtbot, monkeypatch, tmp_path):
    monkeypatch.setattr(
        page_module,
        "build_multi_site_topology_snapshot",
        lambda **kwargs: SimpleNamespace(
            snapshot_id="topology_001",
            generated_at="2026-04-22 10:00:00",
            site_count=1,
            group_count=1,
            camera_total=1,
            high_risk_count=0,
            markdown_path=str(tmp_path / "topology.md"),
            json_path=str(tmp_path / "topology.json"),
            nodes=[
                SimpleNamespace(node_id="group_a", label="group-a", node_type="区域", group_name="group-a", status="正常", risk_score=18.0, camera_total=1, open_ticket_total=0, x=80, y=70),
                SimpleNamespace(node_id="site_a", label="site-a", node_type="站点", group_name="group-a", status="低", risk_score=18.0, camera_total=1, open_ticket_total=0, model_path="yolov8/weights/site_best.pt", x=120, y=180),
            ],
            edges=[SimpleNamespace(source_id="group_a", target_id="site_a", relation="包含", status="低")],
        ),
    )
    monkeypatch.setattr(page_module.ToastNotification, "show_message", staticmethod(lambda *args, **kwargs: None))

    page = page_module.MultiSiteTopologyPage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert page._support_table.rowCount() > 0
    assert page._support_summary_lbl.text()
    assert page._support_table.item(0, 0).text()


def test_multi_site_topology_page_refresh_failure_reports_error(qtbot, monkeypatch, tmp_path):
    notifications = []
    monkeypatch.setattr(
        page_module,
        "build_multi_site_topology_snapshot",
        lambda **kwargs: (_ for _ in ()).throw(OSError("topology source locked")),
    )
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )

    page = page_module.MultiSiteTopologyPage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert "topology source locked" in page._status_lbl.text()
    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert notifications[-1][1] == "ERROR"
    assert page._site_table.rowCount() == 0
    assert "topology source locked" in page._detail_text.toPlainText()


def test_multi_site_topology_page_open_failure_reports_error(qtbot, monkeypatch, tmp_path):
    notifications = []
    report_path = tmp_path / "topology.md"
    report_path.write_text("# topology", encoding="utf-8")
    monkeypatch.setattr(
        page_module,
        "build_multi_site_topology_snapshot",
        lambda **kwargs: _topology_snapshot(tmp_path, markdown_path=report_path),
    )
    monkeypatch.setattr(page_module.QDesktopServices, "openUrl", staticmethod(lambda url: False))
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )

    page = page_module.MultiSiteTopologyPage(project_root=tmp_path)
    qtbot.addWidget(page)

    page._open_report()

    assert "打开拓扑报告失败" in page._status_lbl.text()
    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert notifications[-1][1] == "ERROR"
    assert "打开拓扑报告失败" in notifications[-1][0]


def test_multi_site_topology_page_jump_failure_reports_status(qtbot, monkeypatch, tmp_path):
    notifications = []
    monkeypatch.setattr(
        page_module,
        "build_multi_site_topology_snapshot",
        lambda **kwargs: _topology_snapshot(tmp_path),
    )
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )

    page = page_module.MultiSiteTopologyPage(project_root=tmp_path)
    qtbot.addWidget(page)
    monkeypatch.setattr(page, "_switch_page", lambda page_id, context=None: False)

    page._jump_ticket_center()

    assert "未找到运维闭环页入口" in page._status_lbl.text()
    assert page._status_lbl.objectName() == "StatusWarningLabel"
    assert notifications[-1][1] == "WARN"
