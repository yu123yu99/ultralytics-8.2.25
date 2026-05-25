from yolov8.gui.widgets import compare_eval_page as compare_eval_page_module


def test_compare_eval_page_uses_extracted_helpers_and_sections(qtbot):
    page = compare_eval_page_module.CompareEvalPage()
    qtbot.addWidget(page)

    assert page is not None
    assert compare_eval_page_module._CompareThread.__module__.endswith(
        "compare_eval_page_helpers"
    )
    assert page._build_ui.__module__.endswith("compare_eval_page_sections")
    assert page._build_control_panel.__module__.endswith(
        "compare_eval_page_sections"
    )
    assert page._build_results_table.__module__.endswith(
        "compare_eval_page_sections"
    )
    assert page._btn.text() == "开始对比"
    assert page._model_list_lbl.text() == "（空）"


def test_compare_eval_page_support_matrix_visible(qtbot):
    page = compare_eval_page_module.CompareEvalPage()
    qtbot.addWidget(page)

    assert page._support_table.rowCount() > 0
    assert page._support_summary_lbl.text()
    assert page._support_table.item(0, 0).text()


def test_compare_eval_page_done_populates_table_with_dynamic_metric_headers(qtbot, monkeypatch):
    page = compare_eval_page_module.CompareEvalPage()
    qtbot.addWidget(page)

    notifications = []
    monkeypatch.setattr(
        compare_eval_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page._on_done(
        {
            "models": [
                {
                    "model_name": "a.pt",
                    "display_metrics": [("Top1", 0.91), ("Top5", 0.98), ("备用指标1", None), ("备用指标2", None)],
                    "speed": {"inference": 4.5},
                },
                {
                    "model_name": "b.pt",
                    "display_metrics": [("Top1", 0.88), ("Top5", 0.97), ("备用指标1", None), ("备用指标2", None)],
                    "speed": {"inference": 3.9},
                },
            ],
            "summary": {
                "primary_metric_label": "Top1",
                "best_primary_metric": 0.91,
                "best_primary_metric_model": "a.pt",
                "metric_columns": ["Top1", "Top5", "备用指标1", "备用指标2"],
                "fastest": 3.9,
                "fastest_model": "b.pt",
            },
        }
    )

    assert page._table.horizontalHeaderItem(1).text() == "Top1"
    assert page._table.rowCount() == 2
    assert page._table.item(0, 0).text() == "a.pt"
    assert page._table.item(0, 1).text() == "0.9100"
    assert page._table.item(1, 5).text() == "3.90"
    assert notifications[-1] == ("模型对比完成。最佳Top1: 0.9100 (a.pt)", "OK")


def test_compare_eval_page_blocks_mixed_task_models(qtbot, monkeypatch):
    page = compare_eval_page_module.CompareEvalPage()
    qtbot.addWidget(page)
    page._model_paths = ["D:/models/a.pt", "D:/models/b-cls.pt"]
    page._data_path = "data/test.yaml"

    notifications = []
    monkeypatch.setattr(
        compare_eval_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page._on_run()

    assert page._thread is None
    assert notifications[-1][1] == "WARN"
    assert "同一任务类型" in notifications[-1][0]


def test_compare_eval_page_refresh_model_list_and_finish(qtbot):
    page = compare_eval_page_module.CompareEvalPage()
    qtbot.addWidget(page)

    page._model_paths = ["D:/models/a.pt", "D:/models/b.pt"]
    page._refresh_model_list()
    page._btn.setEnabled(False)
    page._btn.setText("对比中...")
    page._on_finished()

    assert "a.pt" in page._model_list_lbl.text()
    assert "b.pt" in page._model_list_lbl.text()
    assert page._btn.isEnabled() is True
    assert page._btn.text() == "开始对比"
