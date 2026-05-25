from types import SimpleNamespace

from PySide6.QtWidgets import QWidget

from yolov8.gui.main_window.layout_manager import LayoutManager
from yolov8.gui.widgets import ops_inbox_page as page_module
from yolov8.gui.widgets.nav_bar import NavBar


def _message(**kwargs):
    payload = {
        "message_id": "msg_001",
        "created_at": "2026-04-22 10:00:00",
        "updated_at": "2026-04-22 10:00:00",
        "source_type": "运行守护",
        "source_id": "guard_001",
        "title": "FPS 持续偏低",
        "summary": "低于 5 FPS",
        "severity": "高",
        "status": "待办",
        "target_page": "runtime_guard",
        "site_id": "site_a",
        "site_name": "一号站点",
        "ticket_id": "ticket_guard",
        "reference_path": "",
        "converted_ticket_id": "",
        "read_at": "",
        "priority": 2,
        "priority_label": "高",
        "duplicate_count": 1,
        "reminder_count": 0,
        "push_status": "已推送",
        "last_reminded_at": "",
        "pushed_at": "2026-04-22 10:00:01",
        "fingerprint": "fp_001",
        "merged_source_ids": [],
        "tags": [],
        "suggestions": ["建议先检查模型和视频源。"],
    }
    payload.update(kwargs)
    return SimpleNamespace(**payload)


def test_ops_inbox_page_renders_filters_and_context(qtbot, monkeypatch, tmp_path):
    messages = [
        _message(),
        _message(
            message_id="msg_002",
            source_type="健康预测",
            source_id="health_001",
            title="一号站点 健康预测预警",
            summary="可能掉线",
            ticket_id="",
        ),
        _message(
            message_id="msg_003",
            source_type="策略命中报告",
            source_id="digest_001",
            title="策略日报自动投递",
            summary="命中 2 次，高风险 1 次，节省人工 35 分钟。",
            site_id="site_a",
            site_name="一号站点",
            priority=1,
            priority_label="紧急",
        ),
    ]
    monkeypatch.setattr(page_module, "sync_ops_message_inbox", lambda **kwargs: messages)
    monkeypatch.setattr(page_module, "list_ops_inbox_messages", lambda **kwargs: messages)
    monkeypatch.setattr(page_module.ToastNotification, "show_message", staticmethod(lambda *args, **kwargs: None))

    page = page_module.OpsInboxPage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert page._table.rowCount() == 3
    assert page._table.columnCount() == 8
    assert page._table.item(0, 2).text() == "高"
    assert page._source_combo.findData("策略命中报告") >= 0

    page._source_combo.setCurrentIndex(page._source_combo.findData("健康预测"))
    assert page._table.rowCount() == 1

    page._source_combo.setCurrentIndex(page._source_combo.findData("策略命中报告"))
    assert page._table.rowCount() == 1

    page._source_combo.setCurrentIndex(page._source_combo.findData("健康预测"))
    page._priority_combo.setCurrentIndex(page._priority_combo.findData(2))
    assert page._table.rowCount() == 1

    page._source_combo.setCurrentIndex(page._source_combo.findData("全部"))
    page.apply_navigation_context({"ticket_id": "ticket_guard"})
    assert "FPS 持续偏低" in page._detail_text.toPlainText()


def test_ops_inbox_page_registered_in_navigation_and_layout(qtbot):
    nav = NavBar()
    qtbot.addWidget(nav)
    assert "ops_governance_hub" in nav._buttons
    assert "ops_inbox" not in nav._buttons

    container = QWidget()
    qtbot.addWidget(container)
    manager = LayoutManager(container)
    assert "ops_inbox" not in manager._lazy_registry
    assert "ops_governance_hub" in manager._lazy_registry
    assert manager._resolve_page_alias("ops_inbox") == (
        "ops_governance_hub",
        {"ops_governance_tab": "ops_inbox"},
    )
