from types import SimpleNamespace

from yolov8.gui.widgets import multi_site_batch_tasks_page as page_module


def _site(**kwargs):
    return SimpleNamespace(
        site_id=kwargs.get("site_id", "site_a"),
        site_name=kwargs.get("site_name", "一号站点"),
        project_root=kwargs.get("project_root", ""),
        enabled=kwargs.get("enabled", True),
        group_name=kwargs.get("group_name", "华东"),
        note=kwargs.get("note", ""),
    )


def _schedule(**kwargs):
    return SimpleNamespace(
        schedule_id=kwargs.get("schedule_id", "schedule_001"),
        task_type=kwargs.get("task_type", "validate"),
        site_group=kwargs.get("site_group", "华东"),
        hour=kwargs.get("hour", 2),
        minute=kwargs.get("minute", 0),
        enabled=kwargs.get("enabled", True),
        retry_limit=kwargs.get("retry_limit", 1),
        retry_interval_minutes=kwargs.get("retry_interval_minutes", 30),
        next_run_at=kwargs.get("next_run_at", "2026-04-23 02:00:00"),
        last_status=kwargs.get("last_status", "待执行"),
        note=kwargs.get("note", "夜间批量验证"),
    )


def _queue(**kwargs):
    return SimpleNamespace(
        queue_id=kwargs.get("queue_id", "queue_001"),
        status=kwargs.get("status", "排队中"),
        task_type=kwargs.get("task_type", "validate"),
        site_group=kwargs.get("site_group", "华东"),
        scheduled_for=kwargs.get("scheduled_for", "2026-04-23 02:00:00"),
        attempts=kwargs.get("attempts", 0),
        max_retries=kwargs.get("max_retries", 1),
        retry_interval_minutes=kwargs.get("retry_interval_minutes", 30),
        next_retry_at=kwargs.get("next_retry_at", ""),
        last_error=kwargs.get("last_error", ""),
        last_task_id=kwargs.get("last_task_id", ""),
        report_path=kwargs.get("report_path", ""),
    )


def test_multi_site_batch_tasks_page_supports_schedule_and_queue_cycle(qtbot, monkeypatch, tmp_path):
    notifications = []
    saved_calls = []
    state = {"queue_report": "", "queue_status": "排队中", "task_id": ""}

    monkeypatch.setattr(
        page_module,
        "list_multi_site_registry_sites",
        lambda **kwargs: [_site(project_root=str(tmp_path / "site_a")), _site(site_id="site_b", site_name="二号站点", group_name="华南", project_root=str(tmp_path / "site_b"))],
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
    monkeypatch.setattr(page_module, "list_multi_site_batch_tasks", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_multi_site_batch_schedules", lambda **kwargs: [_schedule()])
    monkeypatch.setattr(
        page_module,
        "list_multi_site_batch_queue_items",
        lambda **kwargs: [_queue(status=state["queue_status"], last_task_id=state["task_id"], report_path=state["queue_report"])],
    )

    def _save_schedule(**kwargs):
        saved_calls.append(kwargs)
        return _schedule(
            task_type=kwargs["task_type"],
            site_group=kwargs["site_group"],
            hour=kwargs["hour"],
            minute=kwargs["minute"],
            retry_limit=kwargs["retry_limit"],
            retry_interval_minutes=kwargs["retry_interval_minutes"],
            note=kwargs["note"],
        )

    def _run_cycle(**kwargs):
        state["queue_report"] = str(tmp_path / "processed.md")
        state["queue_status"] = "已完成"
        state["task_id"] = "task_009"
        return {
            "queued": [_queue(queue_id="queue_009", status="排队中")],
            "processed": [_queue(queue_id="queue_009", status="已完成", last_task_id="task_009", report_path=state["queue_report"])],
        }

    monkeypatch.setattr(page_module, "save_multi_site_batch_schedule", _save_schedule)
    monkeypatch.setattr(page_module, "run_multi_site_batch_scheduler_cycle", _run_cycle)
    monkeypatch.setattr(page_module, "delete_multi_site_batch_schedule", lambda *args, **kwargs: True)
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )

    page = page_module.MultiSiteBatchTasksPage(project_root=tmp_path)
    qtbot.addWidget(page)

    page._group_combo.setCurrentIndex(page._group_combo.findData("华东"))
    page._task_type_combo.setCurrentIndex(page._task_type_combo.findData("validate"))
    page._note_edit.setText("夜间批量验证")
    page._retry_limit_spin.setValue(2)
    page._retry_interval_spin.setValue(15)
    page._save_schedule()
    page._run_scheduler_cycle(silent=False)

    assert saved_calls
    assert saved_calls[-1]["site_group"] == "华东"
    assert saved_calls[-1]["retry_limit"] == 2
    assert page._scheduler_status_lbl.text().startswith("排程周期已执行")
    assert page._last_open_path.endswith("processed.md")
    assert notifications[0][0].startswith("排程已保存")
    assert notifications[1][0].startswith("排程周期完成")
