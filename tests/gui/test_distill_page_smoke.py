from yolov8.gui.widgets import distill_page as distill_page_module


def test_distill_page_uses_extracted_helpers_and_sections(qtbot):
    page = distill_page_module.DistillPage()
    qtbot.addWidget(page)

    assert page is not None
    assert distill_page_module._DistillThread.__module__.endswith(
        "distill_page_helpers"
    )
    assert page._build_ui.__module__.endswith("distill_page_sections")
    assert page._build_paths_panel.__module__.endswith("distill_page_sections")
    assert page._build_params_panel.__module__.endswith("distill_page_sections")
    assert page._build_log_panel.__module__.endswith("distill_page_sections")
    assert page._btn.text() == "开始蒸馏"


def test_distill_page_result_updates_log_and_notification(qtbot, monkeypatch):
    page = distill_page_module.DistillPage()
    qtbot.addWidget(page)

    notifications = []
    monkeypatch.setattr(
        distill_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page._on_result({"success": True, "best_metrics": {"map50": 0.6789}})

    assert "最佳 mAP50 = 0.6789" in page._log.toPlainText()
    assert notifications[-1][1] == "OK"


def test_distill_page_error_updates_log_and_button(qtbot, monkeypatch):
    page = distill_page_module.DistillPage()
    qtbot.addWidget(page)
    page._btn.setEnabled(False)
    page._btn.setText("蒸馏中...")

    notifications = []
    monkeypatch.setattr(
        distill_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page._on_error("runtime exploded")
    page._on_finished()

    assert "[错误] runtime exploded" in page._log.toPlainText()
    assert page._btn.isEnabled() is True
    assert page._btn.text() == "开始蒸馏"
    assert notifications[-1][1] == "ERROR"
