from yolov8.gui.widgets import incremental_train_page as incremental_train_page_module


def test_incremental_train_page_uses_extracted_helpers_and_sections(qtbot):
    page = incremental_train_page_module.IncrementalTrainPage()
    qtbot.addWidget(page)

    assert page is not None
    assert incremental_train_page_module._IncrementalThread.__module__.endswith(
        "incremental_train_page_helpers"
    )
    assert incremental_train_page_module._ForgettingEvalThread.__module__.endswith(
        "incremental_train_page_helpers"
    )
    assert page._build_ui.__module__.endswith("incremental_train_page_sections")
    assert page._btn_train.text() == "开始增量训练"
    assert page._freeze_spin.value() == 10


def test_incremental_train_page_support_matrix_visible(qtbot):
    page = incremental_train_page_module.IncrementalTrainPage()
    qtbot.addWidget(page)

    assert page._support_table.rowCount() > 0
    assert page._support_summary_lbl.text()
    assert page._support_table.item(0, 0).text()


def test_incremental_train_page_train_done_updates_model_label(qtbot, monkeypatch):
    notifications = []
    monkeypatch.setattr(
        incremental_train_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = incremental_train_page_module.IncrementalTrainPage()
    qtbot.addWidget(page)

    page._on_train_done(
        {
            "success": True,
            "model_path": r"D:\models\incremental_best.pt",
        }
    )

    assert page._new_model == r"D:\models\incremental_best.pt"
    assert page._new_model_lbl.text() == "incremental_best.pt"
    assert notifications[-1] == ("增量训练已完成", "OK")


def test_incremental_train_page_eval_done_updates_summary(qtbot, monkeypatch):
    notifications = []
    monkeypatch.setattr(
        incremental_train_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = incremental_train_page_module.IncrementalTrainPage()
    qtbot.addWidget(page)

    page._on_eval_done(
        {
            "base_map50": 0.8123,
            "current_map50": 0.8011,
            "forgetting_rate": 1.4,
            "performance_maintained": True,
        }
    )

    text = page._eval_result_lbl.text()
    assert "基础模型 mAP50: 0.8123" in text
    assert "当前模型 mAP50: 0.8011" in text
    assert "遗忘率: 1.4%" in text
    assert "性能稳定" in text
    assert "#10B981" in page._eval_result_lbl.styleSheet()
    assert notifications[-1] == ("遗忘率: 1.4% | 稳定", "OK")


def test_forgetting_evaluation_stops_when_updated_model_cannot_load(monkeypatch):
    from yolov8.core import incremental_train
    from ultralytics import YOLO

    class Trainer:
        def __init__(self):
            self.evaluated = False

        def evaluate_forgetting(self, **_kwargs):
            self.evaluated = True
            return {}

    trainer = Trainer()
    monkeypatch.setattr(incremental_train, "create_incremental_trainer", lambda **_kwargs: trainer)
    monkeypatch.setattr(YOLO, "__init__", lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("bad model")))
    thread = incremental_train_page_module._ForgettingEvalThread("base.pt", "bad.pt", "data.yaml")
    errors = []
    completed = []
    thread.error_occurred.connect(errors.append)
    thread.finished_ok.connect(completed.append)

    thread.run()

    assert errors and "Unable to load updated model" in errors[0]
    assert completed == []
    assert trainer.evaluated is False


def test_incremental_thread_emits_error_when_core_training_fails(monkeypatch):
    from yolov8.core import incremental_train

    class Trainer:
        def __init__(self):
            self.cleaned = False

        def train_incremental(self, **_kwargs):
            return {"success": False, "error": "baseline evaluation failed"}

        def get_statistics(self):
            raise AssertionError("failed training must not be reported as completed")

        def cleanup(self):
            self.cleaned = True

    trainer = Trainer()
    monkeypatch.setattr(incremental_train, "create_incremental_trainer", lambda **_kwargs: trainer)
    thread = incremental_train_page_module._IncrementalThread(
        "base.pt",
        "data.yaml",
        1,
        1,
        0.001,
        False,
    )
    errors = []
    completed = []
    thread.error_occurred.connect(errors.append)
    thread.finished_ok.connect(completed.append)

    thread.run()

    assert errors == ["baseline evaluation failed"]
    assert completed == []
    assert trainer.cleaned is True
