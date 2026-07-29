from types import SimpleNamespace

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QScrollArea, QWidget

from yolov8.gui.widgets import model_evaluation_center_page as model_eval_center_module
from yolov8.gui.widgets import multi_site_ops_center_page as multi_site_center_module
from yolov8.gui.widgets import safety_audit_center_page as safety_center_module
from yolov8.gui.widgets import system_ops_center_page as system_ops_center_module
from yolov8.gui.main_window.window import MainWindow
from yolov8.gui.main_window.layout_manager import LayoutManager
from yolov8.gui.widgets.command_palette_dialog import CommandPaletteDialog
from yolov8.gui.widgets.dataset_page import DatasetPage
from yolov8.gui.widgets.industrial_access_center_page import IndustrialAccessCenterPage
from yolov8.gui.widgets.lazy_tab_center_page import LazyTabCenterPage
from yolov8.gui.widgets.model_delivery_page import ModelDeliveryCenterPage
from yolov8.gui.widgets.model_evaluation_center_page import ModelEvaluationCenterPage
from yolov8.gui.widgets.multi_site_ops_center_page import MultiSiteOpsCenterPage
from yolov8.gui.widgets.nav_bar import NavBar
from yolov8.gui.widgets.ops_governance_hub_page import OpsGovernanceHubPage
from yolov8.gui.widgets.plugin_ecosystem_center_page import PluginEcosystemCenterPage
from yolov8.gui.widgets.safety_audit_center_page import SafetyAuditCenterPage
from yolov8.gui.widgets.system_ops_center_page import SystemOpsCenterPage


HIDDEN_OPS_GOVERNANCE_ENTRIES = {
    "ops_closed_loop",
    "ops_governance_center",
    "ops_config_approval",
    "ops_inbox",
    "ops_policy_orchestration",
    "ops_policy_delivery_center",
    "ops_periodic_report_center",
}

HIDDEN_MULTI_SITE_ENTRIES = {
    "camera_health_history",
    "multi_site_registry",
    "multi_site_batch",
    "multi_site_batch_report",
    "multi_site_health",
    "multi_site_topology",
    "multi_site_effect_compare",
    "field_acceptance_score",
}

HIDDEN_MODEL_EVALUATION_ENTRIES = {
    "validate",
    "compare",
    "profiler",
}

HIDDEN_INDUSTRIAL_ACCESS_ENTRIES = {
    "multicam",
    "rtsp_manager",
    "calibration",
    "radar_3d",
    "map_fusion",
    "protocol_hub",
}

HIDDEN_SAFETY_AUDIT_ENTRIES = {
    "industrial_safety",
    "security_hub",
    "audit_log",
    "alert_rule",
    "notification_hub",
}

HIDDEN_SYSTEM_OPS_ENTRIES = {
    "api",
    "mlops",
    "cluster",
    "acceptance_report_center",
}

HIDDEN_PLUGIN_ECOSYSTEM_ENTRIES = {
    "plugins",
    "market",
}


class _ContextFailurePage(QWidget):
    def apply_navigation_context(self, context):
        raise RuntimeError("context handler failed")


class _ContextFailureCenterPage(LazyTabCenterPage):
    TITLE = "上下文失败中心"
    SHOW_OVERVIEW = False
    TAB_DEFS = (("failing_context", "失败上下文", "unused", "UnusedPage"),)

    def _make_factory(self, module_path: str, class_name: str):
        return lambda: _ContextFailurePage(parent=self)


def _nav_ids() -> list[str]:
    return [
        page_id
        for _title, _expanded, items in NavBar._SECTIONS
        for page_id, _label, _icon in items
    ]


def test_nav_groups_dataset_mix_and_multi_site_entries(qtbot):
    nav = NavBar()
    qtbot.addWidget(nav)
    nav_ids = _nav_ids()

    assert "dataset" in nav_ids
    assert "dataset_mix" not in nav_ids
    assert "multi_site_ops_center" in nav_ids
    assert HIDDEN_MULTI_SITE_ENTRIES.isdisjoint(nav_ids)
    assert "ops_governance_hub" in nav_ids
    assert HIDDEN_OPS_GOVERNANCE_ENTRIES.isdisjoint(nav_ids)
    assert "model_evaluation_center" in nav_ids
    assert HIDDEN_MODEL_EVALUATION_ENTRIES.isdisjoint(nav_ids)
    assert "industrial_access_center" in nav_ids
    assert HIDDEN_INDUSTRIAL_ACCESS_ENTRIES.isdisjoint(nav_ids)
    assert "safety_audit_center" in nav_ids
    assert HIDDEN_SAFETY_AUDIT_ENTRIES.isdisjoint(nav_ids)
    assert "system_ops_center" in nav_ids
    assert HIDDEN_SYSTEM_OPS_ENTRIES.isdisjoint(nav_ids)
    assert "plugin_ecosystem_center" in nav_ids
    assert HIDDEN_PLUGIN_ECOSYSTEM_ENTRIES.isdisjoint(nav_ids)


def test_nav_set_page_maps_hidden_entries_to_center(qtbot):
    emitted = []
    nav = NavBar()
    qtbot.addWidget(nav)
    nav.page_changed.connect(emitted.append)

    nav.set_page("multi_site_batch_report")
    nav.set_page("dataset_mix")
    nav.set_page("ops_policy_orchestration")
    nav.set_page("compare")
    nav.set_page("rtsp_manager")
    nav.set_page("security_hub")
    nav.set_page("acceptance_report_center")
    nav.set_page("market")

    assert emitted[-8:] == [
        "multi_site_ops_center",
        "dataset",
        "ops_governance_hub",
        "model_evaluation_center",
        "industrial_access_center",
        "safety_audit_center",
        "system_ops_center",
        "plugin_ecosystem_center",
    ]


def test_nav_visual_state_can_expand_collapsed_sidebar(qtbot):
    nav = NavBar()
    qtbot.addWidget(nav)

    assert nav.maximumWidth() == nav._COLLAPSED_W
    assert (
        "\u60ac\u505c\u5de6\u4fa7\u5bfc\u822a\u53ef\u5c55\u5f00\u6587\u5b57"
        in nav._buttons["home"].statusTip()
    )
    assert all(button.accessibleName() for button in nav._buttons.values())
    assert nav._buttons["home"].accessibleName() == "主控台"

    nav._apply_visual_collapsed_state(False, animated=False)

    assert nav.maximumWidth() == nav._EXPANDED_W
    assert nav._logo_lbl.text() == "● YOLO"
    assert nav._toggle_btn.toolTip() == "收缩导航栏"

    nav._apply_visual_collapsed_state(True, animated=False)

    assert nav.maximumWidth() == nav._COLLAPSED_W
    assert nav._logo_lbl.text() == "●"
    assert nav._toggle_btn.toolTip() == "展开导航栏"


def test_layout_manager_registers_centers_and_aliases_hidden_entries(qtbot):
    container = QWidget()
    qtbot.addWidget(container)
    manager = LayoutManager(container)

    assert "dataset_mix" not in manager._lazy_registry
    assert "ops_governance_hub" in manager._lazy_registry
    assert "multi_site_ops_center" in manager._lazy_registry
    assert "model_evaluation_center" in manager._lazy_registry
    assert "industrial_access_center" in manager._lazy_registry
    assert "safety_audit_center" in manager._lazy_registry
    assert "system_ops_center" in manager._lazy_registry
    assert "plugin_ecosystem_center" in manager._lazy_registry
    assert HIDDEN_OPS_GOVERNANCE_ENTRIES.isdisjoint(manager._lazy_registry)
    assert HIDDEN_MULTI_SITE_ENTRIES.isdisjoint(manager._lazy_registry)
    assert HIDDEN_MODEL_EVALUATION_ENTRIES.isdisjoint(manager._lazy_registry)
    assert HIDDEN_INDUSTRIAL_ACCESS_ENTRIES.isdisjoint(manager._lazy_registry)
    assert HIDDEN_SAFETY_AUDIT_ENTRIES.isdisjoint(manager._lazy_registry)
    assert HIDDEN_SYSTEM_OPS_ENTRIES.isdisjoint(manager._lazy_registry)
    assert HIDDEN_PLUGIN_ECOSYSTEM_ENTRIES.isdisjoint(manager._lazy_registry)
    assert (
        manager._lazy_registry["ops_governance_hub"]().__class__ is OpsGovernanceHubPage
    )
    assert (
        manager._lazy_registry["multi_site_ops_center"]().__class__
        is MultiSiteOpsCenterPage
    )
    assert (
        manager._lazy_registry["model_evaluation_center"]().__class__
        is ModelEvaluationCenterPage
    )
    assert (
        manager._lazy_registry["industrial_access_center"]().__class__
        is IndustrialAccessCenterPage
    )
    assert (
        manager._lazy_registry["safety_audit_center"]().__class__
        is SafetyAuditCenterPage
    )
    assert (
        manager._lazy_registry["system_ops_center"]().__class__ is SystemOpsCenterPage
    )
    assert (
        manager._lazy_registry["plugin_ecosystem_center"]().__class__
        is PluginEcosystemCenterPage
    )

    assert manager._resolve_page_alias("ops_closed_loop") == (
        "ops_governance_hub",
        {"ops_governance_tab": "ops_closed_loop"},
    )
    assert manager._resolve_page_alias("dataset_mix") == (
        "dataset",
        {"dataset_tab": "dataset_mix"},
    )
    target, context = manager._resolve_page_alias(
        "multi_site_batch_report",
        {"source_page": "test"},
    )
    assert target == "multi_site_ops_center"
    assert context["multi_site_tab"] == "multi_site_batch_report"
    assert context["source_page"] == "test"
    assert manager._resolve_page_alias("validate") == (
        "model_evaluation_center",
        {"model_evaluation_tab": "validate"},
    )
    assert manager._resolve_page_alias("rtsp_manager") == (
        "industrial_access_center",
        {"industrial_access_tab": "rtsp_manager"},
    )
    assert manager._resolve_page_alias("security_hub") == (
        "safety_audit_center",
        {"safety_audit_tab": "security_hub"},
    )
    assert manager._resolve_page_alias("acceptance_report_center") == (
        "system_ops_center",
        {"system_ops_tab": "acceptance_report_center"},
    )
    assert manager._resolve_page_alias("market") == (
        "plugin_ecosystem_center",
        {"plugin_ecosystem_tab": "market"},
    )


def test_layout_manager_wraps_dense_top_level_pages_for_compact_heights(qtbot):
    container = QWidget()
    qtbot.addWidget(container)
    manager = LayoutManager(container)

    manager.switch_page("train")
    host = manager._stacked.currentWidget()

    assert isinstance(host, QScrollArea)
    assert host.objectName() == "TopLevelPageScrollArea"
    assert host.widget() is manager._pages["train"]
    assert host.widget().property("topLevelPage") is True


def test_lazy_center_wraps_loaded_dense_tabs_in_scroll_area(qtbot):
    page = ModelEvaluationCenterPage()
    qtbot.addWidget(page)

    loaded = page.set_current_tab("validate")
    tab_index = page._tabs.currentIndex()
    wrapper = page._tabs.widget(tab_index)

    assert loaded is not None
    assert isinstance(wrapper, QScrollArea)
    assert wrapper.objectName() == "CenterTabScrollArea"
    assert wrapper.widget() is loaded
    assert loaded.property("centerTabPage") is True
    assert loaded.minimumWidth() >= loaded.minimumSizeHint().width()


def test_dataset_context_opens_dataset_mix_tab(qtbot):
    page = DatasetPage()
    qtbot.addWidget(page)

    page.apply_navigation_context({"dataset_tab": "dataset_mix"})

    assert page._dataset_tab_ids[page._dataset_tabs.currentIndex()] == "dataset_mix"


def test_layout_manager_dataset_mix_alias_opens_dataset_center_tab(qtbot):
    container = QWidget()
    qtbot.addWidget(container)
    manager = LayoutManager(container)

    manager.switch_page_with_context("dataset_mix", {})

    page = manager._pages["dataset"]
    assert isinstance(page, DatasetPage)
    assert page._dataset_tab_ids[page._dataset_tabs.currentIndex()] == "dataset_mix"


def test_layout_manager_get_page_resolves_hidden_alias_to_center_tab(qtbot):
    container = QWidget()
    qtbot.addWidget(container)
    manager = LayoutManager(container)

    validate_page = manager.get_page("validate")
    plugin_page = manager.get_page("plugins")
    acceptance_page = manager.get_page("acceptance_report_center")

    assert validate_page is manager.get_loaded_center_tab(
        "model_evaluation_center", "validate"
    )
    assert plugin_page is manager.get_loaded_center_tab(
        "plugin_ecosystem_center", "plugins"
    )
    assert acceptance_page is manager.get_loaded_center_tab(
        "system_ops_center",
        "acceptance_report_center",
    )
    assert "validate" not in manager._pages
    assert "plugins" not in manager._pages
    assert "acceptance_report_center" not in manager._pages
    assert set(manager._pages["model_evaluation_center"]._loaded_pages) == {"validate"}
    assert set(manager._pages["plugin_ecosystem_center"]._loaded_pages) == {"plugins"}
    assert set(manager._pages["system_ops_center"]._loaded_pages) == {
        "acceptance_report_center"
    }


def test_main_window_command_target_opens_alert_and_rtsp_center_tabs(qtbot):
    container = QWidget()
    qtbot.addWidget(container)
    manager = LayoutManager(container)

    class _NavBar:
        def blockSignals(self, _blocked):
            return False

        def set_page(self, _page_id):
            return None

    class _Window:
        nav_bar = _NavBar()
        _layout_manager = manager

        @staticmethod
        def open_quick_action(_page_id):
            return False

    window = _Window()

    MainWindow._open_command_target(window, "alert_rule")
    safety_center = manager._pages["safety_audit_center"]
    assert _current_center_tab_id(safety_center) == "alert_rule"
    alert_rule_page = manager.get_loaded_center_tab("safety_audit_center", "alert_rule")
    assert alert_rule_page is not None

    MainWindow._open_command_target(window, "rtsp_manager")
    industrial_center = manager._pages["industrial_access_center"]
    assert _current_center_tab_id(industrial_center) == "rtsp_manager"
    assert (
        manager.get_loaded_center_tab("industrial_access_center", "rtsp_manager")
        is not None
    )
    alert_rule_page.close()


def _current_center_tab_id(page) -> str:
    if hasattr(page, "_tab_id_for_index"):
        return page._tab_id_for_index(page._tabs.currentIndex())
    return page.TAB_DEFS[page._tabs.currentIndex()][0]


def test_new_center_pages_open_hidden_tabs_from_context(qtbot):
    pages_and_contexts = [
        (ModelEvaluationCenterPage(), {"model_evaluation_tab": "compare"}, "compare"),
        (
            IndustrialAccessCenterPage(),
            {"industrial_access_tab": "rtsp_manager"},
            "rtsp_manager",
        ),
        (SafetyAuditCenterPage(), {"safety_audit_tab": "security_hub"}, "security_hub"),
        (
            SystemOpsCenterPage(),
            {"system_ops_tab": "acceptance_report_center"},
            "acceptance_report_center",
        ),
        (PluginEcosystemCenterPage(), {"plugin_ecosystem_tab": "market"}, "market"),
    ]

    for page, context, expected_tab_id in pages_and_contexts:
        qtbot.addWidget(page)
        page.apply_navigation_context(context)
        assert _current_center_tab_id(page) == expected_tab_id


def test_center_pages_start_with_overview_and_track_recent_tabs(qtbot):
    page = ModelEvaluationCenterPage()
    qtbot.addWidget(page)

    assert page._tabs.tabText(0) == "概览"
    assert _current_center_tab_id(page) == ""
    assert page._recent_lbl.text() == "最近使用：暂无"
    assert page._status_value_labels["功能入口"].text() == "3"
    assert page._status_value_labels["已加载模块"].text() == "0"

    page.set_current_tab("compare")

    assert _current_center_tab_id(page) == "compare"
    assert "多模型对比" in page._recent_lbl.text()
    assert page._status_value_labels["已加载模块"].text() == "1"
    assert page._status_value_labels["最近使用"].text() == "1"


def test_lazy_center_keeps_tab_open_when_child_context_handler_fails(qtbot):
    page = _ContextFailureCenterPage()
    qtbot.addWidget(page)

    loaded = page.set_current_tab(
        "failing_context",
        context={"target_tab": "failing_context", "site_id": "site_a"},
    )

    assert loaded is not None
    assert page._tabs.currentIndex() == 0
    assert page._loaded_pages["failing_context"] is loaded


def test_center_overview_uses_real_business_status_sources(qtbot, monkeypatch):
    monkeypatch.setattr(
        model_eval_center_module,
        "list_validation_report_records",
        lambda limit=1: [
            SimpleNamespace(
                model_path="D:/models/factory_best.pt",
                title="模型验证报告",
                generated_at="2026-05-02 10:00:00",
                metrics={"map50": 0.9123},
            )
        ],
    )
    model_page = ModelEvaluationCenterPage()
    qtbot.addWidget(model_page)
    assert model_page._status_value_labels["最近验证"].text() == "factory_best.pt"

    monkeypatch.setattr(
        multi_site_center_module,
        "list_multi_site_registry_sites",
        lambda project_root=None: [
            SimpleNamespace(enabled=True),
            SimpleNamespace(enabled=False),
        ],
    )
    monkeypatch.setattr(
        multi_site_center_module,
        "list_multi_site_ops_overview",
        lambda project_root=None, limit=100: [
            SimpleNamespace(risk_level="高", risk_score=82.0, open_ticket_total=2),
            SimpleNamespace(risk_level="低", risk_score=12.0, open_ticket_total=0),
        ],
    )
    multi_page = MultiSiteOpsCenterPage()
    qtbot.addWidget(multi_page)
    assert multi_page._status_value_labels["启用站点"].text() == "1/2"
    assert multi_page._status_value_labels["风险站点"].text() == "1"
    assert multi_page._status_value_labels["未结工单"].text() == "2"

    monkeypatch.setattr(
        safety_center_module,
        "list_alert_tickets",
        lambda: [
            SimpleNamespace(status="待处理"),
            SimpleNamespace(status="已完成"),
        ],
    )
    monkeypatch.setattr(
        safety_center_module,
        "list_runtime_guard_alert_events",
        lambda limit=50: [
            SimpleNamespace(severity="高"),
            SimpleNamespace(severity="低"),
        ],
    )
    safety_page = SafetyAuditCenterPage()
    qtbot.addWidget(safety_page)
    assert safety_page._status_value_labels["未处理告警"].text() == "1"
    assert safety_page._status_value_labels["高危事件"].text() == "1"


def test_system_ops_overview_reads_config_and_registry(qtbot, monkeypatch):
    class FakeConfig:
        def get(self, key, default=None):
            return {"api.host": "127.0.0.1", "api.port": 9001}.get(key, default)

    monkeypatch.setattr(system_ops_center_module, "GUIConfigManager", FakeConfig)
    monkeypatch.setattr(
        system_ops_center_module,
        "list_multi_site_registry_sites",
        lambda project_root=None: [
            SimpleNamespace(enabled=True),
            SimpleNamespace(enabled=True),
        ],
    )

    page = SystemOpsCenterPage()
    qtbot.addWidget(page)

    assert page._status_value_labels["API 端点"].text() == "127.0.0.1:9001"
    assert page._status_value_labels["集群站点"].text() == "2/2"


def test_command_palette_lists_and_filters_hidden_targets(qtbot):
    CommandPaletteDialog._reset_state_for_tests()
    entries = MainWindow._build_command_palette_entries()
    page_ids = {entry["page_id"] for entry in entries}

    assert {"validate", "rtsp_manager", "market", "ops_policy_orchestration"}.issubset(
        page_ids
    )

    dialog = CommandPaletteDialog(entries)
    qtbot.addWidget(dialog)
    dialog._search_edit.setText("RTSP")

    assert dialog._result_list.count() >= 1
    assert dialog._result_list.item(0).data(Qt.ItemDataRole.UserRole) == "rtsp_manager"
    assert "【RTSP】" in dialog._result_list.item(0).text()


def test_command_palette_supports_pinyin_recent_and_favorites(qtbot):
    CommandPaletteDialog._reset_state_for_tests()
    entries = MainWindow._build_command_palette_entries()

    dialog = CommandPaletteDialog(entries)
    qtbot.addWidget(dialog)
    dialog._search_edit.setText("mxpg")

    assert dialog._result_list.count() >= 1
    assert dialog._result_list.item(0).data(Qt.ItemDataRole.UserRole) in {
        "validate",
        "compare",
        "profiler",
    }

    dialog._search_edit.setText("chajian")
    assert dialog._result_list.count() >= 1
    assert dialog._result_list.item(0).data(Qt.ItemDataRole.UserRole) in {
        "plugins",
        "market",
        "plugin_ecosystem_center",
    }

    dialog._search_edit.setText("RTSP")
    dialog._activate_current()
    assert CommandPaletteDialog._recent_page_ids[0] == "rtsp_manager"

    recent_dialog = CommandPaletteDialog(entries)
    qtbot.addWidget(recent_dialog)
    assert (
        recent_dialog._result_list.item(0).data(Qt.ItemDataRole.UserRole)
        == "rtsp_manager"
    )

    recent_dialog._toggle_current_favorite()
    assert "rtsp_manager" in CommandPaletteDialog._favorite_page_ids

    favorite_dialog = CommandPaletteDialog(entries)
    qtbot.addWidget(favorite_dialog)
    assert (
        favorite_dialog._result_list.item(0).data(Qt.ItemDataRole.UserRole)
        == "rtsp_manager"
    )
    assert favorite_dialog._result_list.item(0).text().startswith("[*]")


def test_all_center_pages_start_with_container_smoke_state(qtbot):
    pages = [
        ModelDeliveryCenterPage(),
        ModelEvaluationCenterPage(),
        IndustrialAccessCenterPage(),
        OpsGovernanceHubPage(),
        MultiSiteOpsCenterPage(),
        SafetyAuditCenterPage(),
        SystemOpsCenterPage(),
        PluginEcosystemCenterPage(),
    ]

    for page in pages:
        qtbot.addWidget(page)
        status_values = list(page._status_value_labels.values())
        assert page._tabs.count() == len(page.TAB_DEFS) + 1
        assert page._tabs.tabText(0) == "\u6982\u89c8"
        assert status_values[0].text() == str(len(page.TAB_DEFS))
        assert status_values[1].text() == "0"
        assert page._loaded_pages == {}
        for tab_index, (_tab_id, label, _module_path, _class_name) in enumerate(
            page.TAB_DEFS, start=1
        ):
            assert page._tabs.tabText(tab_index) == label
            assert page._tabs.widget(tab_index).objectName() == "LoadingStatePanel"


def test_command_palette_persists_state_and_suggests_on_no_results(qtbot):
    class MemoryConfig:
        def __init__(self):
            self.data = {}
            self.saved = 0

        def get(self, key, default=None):
            return self.data.get(key, default)

        def set(self, key, value):
            self.data[key] = value

        def save(self):
            self.saved += 1

    CommandPaletteDialog._reset_state_for_tests()
    entries = MainWindow._build_command_palette_entries()
    config = MemoryConfig()

    dialog = CommandPaletteDialog(entries, config_manager=config)
    qtbot.addWidget(dialog)
    dialog._search_edit.setText("RTSP")
    dialog._activate_current()

    assert config.data["gui.command_palette.recent"][0] == "rtsp_manager"
    assert config.saved >= 1

    restored = CommandPaletteDialog(entries, config_manager=config)
    qtbot.addWidget(restored)
    assert (
        restored._result_list.item(0).data(Qt.ItemDataRole.UserRole) == "rtsp_manager"
    )

    restored._toggle_current_favorite()
    assert "rtsp_manager" in config.data["gui.command_palette.favorites"]

    restored._search_edit.setText("not-a-real-command")
    assert not restored._empty_state.isHidden()
    assert restored._result_list.count() >= 3
    assert (
        restored._result_list.item(0).data(Qt.ItemDataRole.UserRole) == "rtsp_manager"
    )


def test_command_palette_dataset_target_does_not_open_legacy_dialog(qtbot, monkeypatch):
    window = MainWindow()
    qtbot.addWidget(window)
    opened_dialogs = []
    monkeypatch.setattr(window, "open_dialog_by_name", opened_dialogs.append)

    window._open_command_target("dataset")

    assert opened_dialogs == []
    assert window._layout_manager.get_page("dataset") is not None


def test_dataset_workflow_guides_local_and_external_targets(qtbot):
    page = DatasetPage()
    qtbot.addWidget(page)

    assert page._dataset_tab_ids[0] == "workflow"

    page._open_workflow_target("quality")
    assert page._dataset_tab_ids[page._dataset_tabs.currentIndex()] == "quality"

    page._open_workflow_target("flywheel")
    assert page._last_workflow_target == "flywheel"
