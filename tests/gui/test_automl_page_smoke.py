from pathlib import Path

from PySide6.QtWidgets import QFrame, QLabel, QStyle, QStyleOptionButton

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
    assert page.objectName() == "AutoMLPage"
    assert page._model_lbl.objectName() == "SecondaryText"
    assert page._data_lbl.objectName() == "SecondaryText"
    assert page._strategy_hint.objectName() == "MutedText"
    assert page.findChild(QFrame, "SeparatorLine") is not None

    for label in page.findChildren(QLabel):
        assert label.styleSheet() == ""


def test_automl_page_strategy_hint_updates(qtbot):
    page = automl_page_module.AutoMLPage()
    qtbot.addWidget(page)

    page._on_strategy_changed("tinynas")

    assert "硬件约束" in page._strategy_hint.text()


def test_automl_page_browse_buttons_use_fitted_qt_icons(qtbot):
    page = automl_page_module.AutoMLPage()
    qtbot.addWidget(page)
    page.show()
    qtbot.wait(20)

    for button, accessible_name in (
        (page._btn_model_browse, "选择模型权重文件"),
        (page._btn_data_browse, "选择数据集配置文件"),
    ):
        option = QStyleOptionButton()
        option.initFrom(button)
        option.icon = button.icon()
        option.iconSize = button.iconSize()
        content_rect = button.style().subElementRect(
            QStyle.SubElement.SE_PushButtonContents,
            option,
            button,
        )
        icon_size = button.icon().actualSize(button.iconSize())

        assert button.text() == ""
        assert button.toolTip() == accessible_name
        assert button.accessibleName() == accessible_name
        assert not button.icon().isNull()
        assert button.width() == get_gui_int_default(
            "automl_page.browse_button_width_px"
        )
        assert content_rect.width() >= icon_size.width()
        assert content_rect.height() >= icon_size.height()


def test_automl_page_log_callbacks_escape_content_and_inherit_theme(
    qtbot, monkeypatch
):
    page = automl_page_module.AutoMLPage()
    qtbot.addWidget(page)
    monkeypatch.setattr(
        automl_page_module.ToastNotification,
        "show_message",
        lambda *args, **kwargs: None,
    )

    page._on_trial(3, 0.81234, {"tag": "<unsafe>"})
    page._on_log("<model> ready")
    page._on_error("<failure> reason")

    plain_text = page._log_edit.toPlainText()
    rich_text = page._log_edit.toHtml().lower()
    assert "试验 3 得分=0.8123 参数={'tag': '<unsafe>'}" in plain_text
    assert "<model> ready" in plain_text
    assert "[错误] <failure> reason" in plain_text
    assert "#00e5ff" not in rich_text
    assert "#4b5563" not in rich_text
    assert "#ef4444" not in rich_text


def test_automl_page_done_enables_writeback(qtbot, monkeypatch):
    page = automl_page_module.AutoMLPage()
    qtbot.addWidget(page)

    notifications = []
    monkeypatch.setattr(
        automl_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", **_kwargs: notifications.append((message, level)),
    )

    best = {"best_score": 0.789, "lr0": 0.001, "batch": 16}
    page._on_done(best)

    assert page._best_params == best
    assert page._btn_apply.isEnabled() is True
    assert '"lr0": 0.001' in page._best_text.toPlainText()
    assert notifications[-1] == ("AutoML 搜索完成 | 最佳得分=0.789", "OK")


def test_automl_page_feedback_uses_configured_preview_and_toast_duration(qtbot, monkeypatch):
    page = automl_page_module.AutoMLPage()
    qtbot.addWidget(page)

    defaults = {
        "automl_page.toast_error_message_max_chars": 4,
        "automl_page.toast_error_duration_ms": 1400,
        "automl_page.toast_success_duration_ms": 1200,
    }
    monkeypatch.setattr(
        automl_page_module,
        "get_gui_int_default",
        lambda key: defaults[key],
        raising=False,
    )
    notifications = []
    monkeypatch.setattr(
        automl_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", duration_ms=None, **_kwargs: notifications.append(
            (message, level, duration_ms)
        ),
    )

    page._on_error("abcdefghij")

    assert "abcdefghij" in page._log_edit.toPlainText()
    assert notifications[-1][0].endswith("abcd...")
    assert notifications[-1][1] == "ERROR"
    assert notifications[-1][2] == 1400


def test_automl_page_success_toast_uses_configured_duration(qtbot, monkeypatch):
    page = automl_page_module.AutoMLPage()
    qtbot.addWidget(page)

    monkeypatch.setattr(
        automl_page_module,
        "get_gui_int_default",
        lambda key: {"automl_page.toast_success_duration_ms": 1200}[key],
        raising=False,
    )
    notifications = []
    monkeypatch.setattr(
        automl_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", duration_ms=None, **_kwargs: notifications.append(
            (message, level, duration_ms)
        ),
    )

    page._on_done({"best_score": 0.789})

    assert notifications[-1][1] == "OK"
    assert notifications[-1][2] == 1200


def test_automl_page_apply_error_uses_configured_preview_and_duration(qtbot, monkeypatch):
    import yolov8.optimization.automl as automl_module

    class _DummyTuner:
        def __init__(self, *args, **kwargs):
            self.best_params = None

        def apply_best_params_to_config(self, config_path):
            raise RuntimeError("abcdefghij")

    monkeypatch.setattr(automl_module, "AutoMLTuner", _DummyTuner)
    monkeypatch.setattr(
        automl_page_module,
        "get_gui_int_default",
        lambda key: {
            "automl_page.toast_error_message_max_chars": 4,
            "automl_page.toast_error_duration_ms": 1400,
        }[key],
        raising=False,
    )
    notifications = []
    monkeypatch.setattr(
        automl_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", duration_ms=None, **_kwargs: notifications.append(
            (message, level, duration_ms)
        ),
    )

    page = automl_page_module.AutoMLPage()
    qtbot.addWidget(page)
    page._best_params = {"lr0": 0.001}

    page._on_apply()

    assert notifications[-1][0].endswith("abcd...")
    assert notifications[-1][1] == "ERROR"
    assert notifications[-1][2] == 1400


def test_automl_page_has_no_inline_error_preview_slices():
    source = Path(automl_page_module.__file__).read_text(encoding="utf-8")

    assert "msg[:40]" not in source
    assert "str(exc)[:40]" not in source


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
        lambda message, level="INFO", **_kwargs: notifications.append((message, level)),
    )

    page = automl_page_module.AutoMLPage()
    qtbot.addWidget(page)
    page._config = _DummyConfig()
    page._best_params = {"lr0": 0.001}

    page._on_apply()

    assert applied_paths == [str(tmp_path / "config.yaml")]
    assert notifications[-1][1] == "OK"
