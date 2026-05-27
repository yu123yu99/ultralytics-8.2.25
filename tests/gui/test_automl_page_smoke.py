from yolov8.gui.widgets import automl_page as automl_page_module
from yolov8.gui.widgets import automl_page_helpers as automl_helpers_module
from yolov8.gui.widgets.gui_defaults import get_gui_int_default


def test_automl_page_uses_extracted_helpers_and_sections(qtbot):
    page = automl_page_module.AutoMLPage()
    qtbot.addWidget(page)

    assert page is not None
    assert automl_page_module._AutoMLThread.__module__.endswith(
        "automl_page_helpers"
    )
    assert page._build_ui.__module__.endswith("automl_page_sections")
    assert page._strategy_combo.count() == len(automl_helpers_module._STRATEGIES)
    assert page._trials_spin.value() == get_gui_int_default("automl.max_trials")
    assert page._epochs_spin.value() == get_gui_int_default("automl.epochs_per_trial")


def test_automl_page_strategy_hint_updates(qtbot):
    page = automl_page_module.AutoMLPage()
    qtbot.addWidget(page)

    page._on_strategy_changed("tinynas")

    assert "硬件约束" in page._strategy_hint.text()


def test_automl_page_done_enables_writeback(qtbot, monkeypatch):
    page = automl_page_module.AutoMLPage()
    qtbot.addWidget(page)

    notifications = []
    monkeypatch.setattr(
        automl_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    best = {"best_score": 0.789, "lr0": 0.001, "batch": 16}
    page._on_done(best)

    assert page._best_params == best
    assert page._btn_apply.isEnabled() is True
    assert '"lr0": 0.001' in page._best_text.toPlainText()
    assert notifications[-1] == ("AutoML 搜索完成 | 最佳得分=0.789", "OK")


def test_automl_page_apply_uses_active_config_path(qtbot, monkeypatch, tmp_path):
    import yolov8.optimization.automl as automl_module

    applied_paths = []
    notifications = []

    class _DummyConfig:
        config_path = tmp_path / "config.yaml"

    class _DummyTuner:
        def __init__(self, *args, **kwargs):
            self.best_params = None

        def apply_best_params_to_config(self, config_path):
            applied_paths.append(config_path)
            return True

    monkeypatch.setattr(automl_module, "AutoMLTuner", _DummyTuner)
    monkeypatch.setattr(
        automl_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = automl_page_module.AutoMLPage()
    qtbot.addWidget(page)
    page._config = _DummyConfig()
    page._best_params = {"lr0": 0.001}

    page._on_apply()

    assert applied_paths == [str(tmp_path / "config.yaml")]
    assert notifications[-1][1] == "OK"
