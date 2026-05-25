from types import SimpleNamespace

from yolov8.gui.widgets import alert_rule_page as alert_rule_page_module
from yolov8.gui.widgets.toast_notification import ToastNotification


def test_alert_rule_page_phase2_replay_actions(qtbot, monkeypatch):
    monkeypatch.setattr(alert_rule_page_module.AlertRulePage, "_init_engine", lambda self: None)
    notifications = []
    monkeypatch.setattr(
        "yolov8.utils.ops_feature_hub.save_alert_replay_report_ticket",
        lambda report_id, **kwargs: SimpleNamespace(ticket_id="ticket_2", status="处理中"),
    )
    monkeypatch.setattr(
        "yolov8.utils.ops_feature_hub.push_alert_replay_false_positive_samples",
        lambda report_id, **kwargs: [SimpleNamespace(sample_id="sample_1"), SimpleNamespace(sample_id="sample_2")],
    )
    monkeypatch.setattr(
        ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = alert_rule_page_module.AlertRulePage()
    qtbot.addWidget(page)
    page._last_replay_report_id = "replay_1"

    assert page._replay_ticket_btn.text() == "保存为复盘工单"
    assert page._replay_active_learning_btn.text() == "误报送主动学习池"

    page._on_save_replay_ticket()
    assert "ticket_2" in page._event_log.toPlainText()
    assert notifications[-1] == ("回放结果已保存为复盘工单", "OK")

    page._on_push_replay_false_positive()
    assert "2" in page._event_log.toPlainText()
    assert notifications[-1] == ("已送入主动学习池 2 个样本", "OK")
