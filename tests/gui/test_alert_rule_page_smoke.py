import types

from yolov8.apps.alert_rule_engine import AlertRuleEngine
from yolov8.gui.widgets import alert_rule_page as alert_rule_page_module
from yolov8.gui.widgets.gui_defaults import (
    get_gui_default,
    get_gui_float_default,
    get_gui_int_default,
)


def test_alert_rule_page_uses_extracted_dialog(qtbot, monkeypatch):
    assert alert_rule_page_module.AlertRulePage._init_engine.__module__.endswith(
        "alert_rule_runtime"
    )
    assert alert_rule_page_module.AlertRulePage._on_alert_event.__module__.endswith(
        "alert_rule_runtime"
    )
    assert alert_rule_page_module.AlertRulePage._on_test_rule.__module__.endswith(
        "alert_rule_runtime"
    )
    assert (
        alert_rule_page_module.AlertRulePage._on_replay_simulation.__module__.endswith(
            "alert_rule_runtime"
        )
    )

    monkeypatch.setattr(
        alert_rule_page_module.AlertRulePage, "_init_engine", lambda self: None
    )

    page = alert_rule_page_module.AlertRulePage()
    qtbot.addWidget(page)

    assert page._rule_table.columnCount() == 5
    assert alert_rule_page_module._RuleEditDialog.__module__.endswith(
        "alert_rule_dialog"
    )
    assert page._make_rule_panel.__func__.__module__.endswith("alert_rule_panels")
    assert page._make_event_panel.__func__.__module__.endswith("alert_rule_panels")
    assert page._btn.__func__.__module__.endswith("alert_rule_panels")

    dialog = alert_rule_page_module._RuleEditDialog(parent=page)
    qtbot.addWidget(dialog)
    assert dialog.windowTitle()
    assert dialog._min_count.value() == get_gui_int_default(
        "alert_rules.condition_min_count"
    )
    assert dialog._min_conf.value() == get_gui_float_default(
        "alert_rules.condition_min_conf"
    )
    assert dialog._cooldown.value() == get_gui_float_default("alert_rules.cooldown_sec")
    assert page._test_conf.value() == get_gui_float_default("alert_rules.test_conf")
    assert dialog._webhook_url.placeholderText() == str(
        get_gui_default("alert_rules.webhook_url_placeholder")
    )


def test_alert_rule_page_add_rule_accepts_dialog_without_qdialog_global(
    qtbot, monkeypatch
):
    monkeypatch.setattr(
        alert_rule_page_module.AlertRulePage, "_init_engine", lambda self: None
    )
    page = alert_rule_page_module.AlertRulePage()
    qtbot.addWidget(page)

    added = []

    class FakeDialog:
        DialogCode = types.SimpleNamespace(Accepted=1)

        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

        def exec(self):
            return 1

        def get_rule(self):
            return types.SimpleNamespace(
                id="rule_1",
                name="规则 1",
                enabled=True,
                cooldown_sec=15,
                condition=types.SimpleNamespace(class_name="no_helmet", min_conf=0.8),
            )

    monkeypatch.setattr(alert_rule_page_module, "_RuleEditDialog", FakeDialog)
    monkeypatch.setattr(page, "_refresh_rule_table", lambda: None)
    page._engine = types.SimpleNamespace(
        add_rule=lambda rule: added.append(rule),
        get_rules=lambda: added,
    )

    page._on_add_rule()

    assert len(added) == 1
    assert page._rule_count_lbl.text() == "规则：1 条"


def test_alert_rule_page_engine_init_delay_uses_config_default(qtbot, monkeypatch):
    monkeypatch.setattr(
        alert_rule_page_module.AlertRulePage, "_init_engine", lambda self: None
    )

    page = alert_rule_page_module.AlertRulePage()
    qtbot.addWidget(page)

    assert page._engine_init_timer.isSingleShot() is True
    assert page._engine_init_timer.isActive() is True
    assert page._engine_init_timer.interval() == get_gui_int_default(
        "alert_rules.engine_init_delay_ms"
    )

    page.close()
    assert page._engine_init_timer.isActive() is False


def test_alert_rule_page_uses_shared_runtime_engine_and_unregisters_listener(
    qtbot,
    monkeypatch,
):
    listeners = []

    class FakeEngine:
        def load_rules(self):
            return 0

        def register_listener(self, callback):
            listeners.append(callback)

        def unregister_listener(self, callback):
            listeners.remove(callback)

        def get_rules(self):
            return []

    engine = FakeEngine()
    monkeypatch.setattr(
        AlertRuleEngine,
        "instance",
        classmethod(lambda _cls, **_kwargs: engine),
    )
    page = alert_rule_page_module.AlertRulePage()
    qtbot.addWidget(page)
    page._engine_init_timer.stop()

    page._init_engine()
    assert page._engine is engine
    assert listeners == [page._on_alert_event]

    page.close()
    assert listeners == []


def test_alert_rule_page_runtime_test_rule_updates_event_log(qtbot, monkeypatch):
    monkeypatch.setattr(
        alert_rule_page_module.AlertRulePage, "_init_engine", lambda self: None
    )
    page = alert_rule_page_module.AlertRulePage()
    qtbot.addWidget(page)

    page._engine = types.SimpleNamespace(
        evaluate=lambda detections: [types.SimpleNamespace(rule_name="规则命中")]
    )
    page._test_class.setText("no_helmet")
    page._test_conf.setValue(0.6)

    page._on_test_rule()

    assert "规则命中" in page._event_log.toPlainText()


def test_alert_rule_page_can_run_replay_simulation(qtbot, monkeypatch):
    monkeypatch.setattr(
        alert_rule_page_module.AlertRulePage, "_init_engine", lambda self: None
    )
    page = alert_rule_page_module.AlertRulePage()
    qtbot.addWidget(page)

    from yolov8.gui.widgets.toast_notification import ToastNotification

    notifications = []
    monkeypatch.setattr(
        ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )
    calls = []
    monkeypatch.setattr(
        "yolov8.utils.ops_feature_hub.run_alert_rule_replay_simulation",
        lambda **kwargs: (
            calls.append(kwargs)
            or types.SimpleNamespace(
                report_id="replay_1",
                frame_count=3,
                hit_count=2,
                possible_false_positive_count=1,
                missed_count=0,
                conflict_count=1,
                markdown_path="runs/ops_center/alert_replay/report.md",
                filter_summary="时间 2026-04-21 00:00:00 ~ 2026-04-21 23:59:59 | 摄像头 cam_a | 规则 rule_1 | 工单 ticket_1",
                findings=["第 2 帧存在误报风险"],
            )
        ),
    )
    page._replay_camera_combo.setEditText("cam_a")
    page._replay_rule_combo.setEditText("rule_1")
    page._replay_ticket_edit.setText("ticket_1")

    page._on_replay_simulation()

    assert calls
    assert calls[-1]["camera_id"] == "cam_a"
    assert calls[-1]["rule_id"] == "rule_1"
    assert calls[-1]["ticket_id"] == "ticket_1"
    assert "仿真回放" in page._event_log.toPlainText()
    assert "筛选" in page._event_log.toPlainText()
    assert "误报风险 1" in page._event_log.toPlainText()
    assert page._status.objectName() == "StatusSuccessLabel"
    assert notifications[-1] == ("告警策略仿真回放已完成", "OK")
