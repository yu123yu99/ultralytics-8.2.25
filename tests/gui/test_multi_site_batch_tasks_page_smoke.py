from types import SimpleNamespace

from PySide6.QtWidgets import QWidget

from yolov8.gui.main_window.layout_manager import LayoutManager
from yolov8.gui.widgets import multi_site_batch_tasks_page as page_module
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


def _task(**kwargs):
    items = kwargs.get(
        "items",
        [
            SimpleNamespace(
                site_name="一号站点",
                group_name="华东",
                status="已完成",
                summary="验证完成",
                report_path="batch.md",
            ),
        ],
    )
    return SimpleNamespace(
        task_id=kwargs.get("task_id", "task_001"),
        created_at=kwargs.get("created_at", "2026-04-22 09:00:00"),
        task_type=kwargs.get("task_type", "validate"),
        site_group=kwargs.get("site_group", "华东"),
        note=kwargs.get("note", "夜间批量验证"),
        total_sites=kwargs.get("total_sites", 1),
        success_count=kwargs.get("success_count", 1),
        failed_count=kwargs.get("failed_count", 0),
        report_path=kwargs.get("report_path", "runs/ops_center/multi_site_batch_tasks/task.md"),
        item_count=len(items),
        items=items,
    )


def _schedule(**kwargs):
    return SimpleNamespace(
        schedule_id=kwargs.get("schedule_id", "schedule_001"),
        enabled=kwargs.get("enabled", True),
        priority=kwargs.get("priority", 5),
        task_type=kwargs.get("task_type", "validate"),
        site_group=kwargs.get("site_group", "华东"),
        hour=kwargs.get("hour", 2),
        minute=kwargs.get("minute", 0),
        concurrency_key=kwargs.get("concurrency_key", "validate"),
        resource_guard_enabled=kwargs.get("resource_guard_enabled", True),
        retry_limit=kwargs.get("retry_limit", 1),
        retry_interval_minutes=kwargs.get("retry_interval_minutes", 30),
        next_run_at=kwargs.get("next_run_at", "2026-04-23 02:00:00"),
        last_status=kwargs.get("last_status", "待执行"),
        note=kwargs.get("note", "夜间批量验证"),
    )


def test_multi_site_batch_tasks_page_can_execute_group_task(qtbot, monkeypatch, tmp_path):
    notifications = []
    execute_calls = []
    monkeypatch.setattr(
        page_module,
        "list_multi_site_registry_sites",
        lambda **kwargs: [
            _site(site_id="site_a", site_name="一号站点", project_root=str(tmp_path / "site_a"), group_name="华东"),
            _site(site_id="site_b", site_name="二号站点", project_root=str(tmp_path / "site_b"), group_name="华南"),
        ],
    )
    monkeypatch.setattr(page_module, "list_multi_site_registry_groups", lambda **kwargs: ["华东", "华南"])
    monkeypatch.setattr(
        page_module,
        "build_multi_site_ops_overview",
        lambda **kwargs: [
            SimpleNamespace(site_id="site_a", latest_stability_status="稳定", risk_score=12.0, open_ticket_total=1),
            SimpleNamespace(site_id="site_b", latest_stability_status="有风险", risk_score=68.0, open_ticket_total=3),
        ],
    )
    monkeypatch.setattr(page_module, "list_multi_site_batch_tasks", lambda **kwargs: [_task()])

    def _execute(*args, **kwargs):
        execute_calls.append({"args": args, "kwargs": kwargs})
        task_type = args[0] if args else kwargs["task_type"]
        return _task(task_type=task_type, site_group=kwargs.get("site_group", "全部站点"))

    monkeypatch.setattr(page_module, "execute_multi_site_batch_task", _execute)
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )

    page = page_module.MultiSiteBatchTasksPage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert page._site_table.rowCount() == 2
    assert page._task_table.rowCount() == 1

    page._group_combo.setCurrentIndex(page._group_combo.findData("华东"))
    page._task_type_combo.setCurrentIndex(page._task_type_combo.findData("validate"))
    page._note_edit.setText("夜间批量验证")
    page._execute_task()

    assert execute_calls
    assert execute_calls[-1]["kwargs"]["site_group"] == "华东"
    assert execute_calls[-1]["args"][0] == "validate"
    assert "夜间批量验证" in page._detail_text.toPlainText()
    assert notifications[-1][0].startswith("批量任务已完成")


def test_multi_site_batch_tasks_page_registered_in_navigation_and_layout(qtbot):
    nav = NavBar()
    qtbot.addWidget(nav)
    assert "multi_site_ops_center" in nav._buttons
    assert "multi_site_batch" not in nav._buttons

    container = QWidget()
    qtbot.addWidget(container)
    manager = LayoutManager(container)
    assert "multi_site_batch" not in manager._lazy_registry
    assert "multi_site_ops_center" in manager._lazy_registry
    assert manager._resolve_page_alias("multi_site_batch") == (
        "multi_site_ops_center",
        {"multi_site_tab": "multi_site_batch"},
    )


def test_multi_site_batch_tasks_page_tracks_selected_report_path(qtbot, monkeypatch, tmp_path):
    monkeypatch.setattr(
        page_module,
        "list_multi_site_registry_sites",
        lambda **kwargs: [_site(site_id="site_a", site_name="site-a", project_root=str(tmp_path / "site_a"))],
    )
    monkeypatch.setattr(page_module, "list_multi_site_registry_groups", lambda **kwargs: ["group-a"])
    monkeypatch.setattr(
        page_module,
        "build_multi_site_ops_overview",
        lambda **kwargs: [SimpleNamespace(site_id="site_a", latest_stability_status="stable", risk_score=12.0, open_ticket_total=1)],
    )
    monkeypatch.setattr(
        page_module,
        "list_multi_site_batch_tasks",
        lambda **kwargs: [
            _task(task_id="task_new", report_path=str(tmp_path / "new.md"), note="latest-report"),
            _task(task_id="task_old", report_path=str(tmp_path / "old.md"), note="history-report"),
        ],
    )

    page = page_module.MultiSiteBatchTasksPage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert page._last_open_path.endswith("new.md")

    page._task_table.selectRow(1)
    qtbot.wait(10)

    assert page._last_open_path.endswith("old.md")


def test_multi_site_batch_tasks_page_support_matrix_visible(qtbot, monkeypatch, tmp_path):
    monkeypatch.setattr(
        page_module,
        "list_multi_site_registry_sites",
        lambda **kwargs: [_site(site_id="site_a", site_name="site-a", project_root=str(tmp_path / "site_a"))],
    )
    monkeypatch.setattr(page_module, "list_multi_site_registry_groups", lambda **kwargs: ["group-a"])
    monkeypatch.setattr(
        page_module,
        "build_multi_site_ops_overview",
        lambda **kwargs: [SimpleNamespace(site_id="site_a", latest_stability_status="stable", risk_score=12.0, open_ticket_total=1)],
    )
    monkeypatch.setattr(page_module, "list_multi_site_batch_tasks", lambda **kwargs: [_task(note="support-matrix")])
    monkeypatch.setattr(page_module, "list_multi_site_batch_schedules", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_multi_site_batch_queue_items", lambda **kwargs: [])

    page = page_module.MultiSiteBatchTasksPage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert page._support_table.rowCount() > 0
    assert page._support_summary_lbl.text()
    assert page._support_table.item(0, 0).text()


def test_multi_site_batch_tasks_page_refresh_failure_reports_error(qtbot, monkeypatch, tmp_path):
    monkeypatch.setattr(
        page_module,
        "list_multi_site_registry_sites",
        lambda **kwargs: (_ for _ in ()).throw(OSError("registry unavailable")),
    )
    monkeypatch.setattr(page_module, "list_multi_site_registry_groups", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "build_multi_site_ops_overview", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_multi_site_batch_tasks", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_multi_site_batch_schedules", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_multi_site_batch_queue_items", lambda **kwargs: [])

    page = page_module.MultiSiteBatchTasksPage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert "registry unavailable" in page._status_lbl.text()
    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert page._group_combo.signalsBlocked() is False
    assert page._site_table.rowCount() == 0
    assert page._task_table.rowCount() == 0
    assert "registry unavailable" in page._detail_text.toPlainText()


def test_multi_site_batch_tasks_page_delete_schedule_failure_reports_error(qtbot, monkeypatch, tmp_path):
    notifications = []
    monkeypatch.setattr(
        page_module,
        "list_multi_site_registry_sites",
        lambda **kwargs: [_site(site_id="site_a", site_name="site-a", project_root=str(tmp_path / "site_a"))],
    )
    monkeypatch.setattr(page_module, "list_multi_site_registry_groups", lambda **kwargs: ["华东"])
    monkeypatch.setattr(
        page_module,
        "build_multi_site_ops_overview",
        lambda **kwargs: [SimpleNamespace(site_id="site_a", latest_stability_status="stable", risk_score=12.0, open_ticket_total=1)],
    )
    monkeypatch.setattr(page_module, "list_multi_site_batch_tasks", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_multi_site_batch_schedules", lambda **kwargs: [_schedule()])
    monkeypatch.setattr(page_module, "list_multi_site_batch_queue_items", lambda **kwargs: [])
    monkeypatch.setattr(
        page_module,
        "delete_multi_site_batch_schedule",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("delete schedule locked")),
    )
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )

    page = page_module.MultiSiteBatchTasksPage(project_root=tmp_path)
    qtbot.addWidget(page)

    page._delete_schedule()

    assert "delete schedule locked" in page._scheduler_status_lbl.text()
    assert page._scheduler_status_lbl.objectName() == "StatusErrorLabel"
    assert notifications[-1][1] == "ERROR"
    assert "delete schedule locked" in notifications[-1][0]
