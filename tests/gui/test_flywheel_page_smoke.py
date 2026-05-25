from yolov8.gui.widgets import flywheel_page as flywheel_page_module


def test_flywheel_page_uses_extracted_helpers_and_sections(qtbot):
    page = flywheel_page_module.FlywheelPage()
    qtbot.addWidget(page)

    assert page is not None
    assert flywheel_page_module._FlowDiagram.__module__.endswith(
        "flywheel_page_helpers"
    )
    assert flywheel_page_module._StatCard.__module__.endswith(
        "flywheel_page_helpers"
    )
    assert flywheel_page_module._FlywheelWorker.__module__.endswith(
        "flywheel_page_helpers"
    )
    assert page._setup_ui.__module__.endswith("flywheel_page_sections")
    assert page._make_history_panel.__module__.endswith("flywheel_page_sections")


def test_flywheel_page_refresh_history_uses_extracted_sections(qtbot):
    page = flywheel_page_module.FlywheelPage()
    qtbot.addWidget(page)
    page._history = [
        {
            "started_at": "2026-04-15T12:00:00",
            "elapsed_sec": 42,
            "step1_mining": {"sampled_hard": 5},
            "step3_validation": {"passed": 3},
            "step4_finetune": {"triggered": True},
        }
    ]

    page._refresh_history()

    assert "1 次" in page._hist_title.text()
