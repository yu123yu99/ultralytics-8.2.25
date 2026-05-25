from yolov8.gui.widgets import attention_page as attention_page_module


def test_attention_page_uses_extracted_helpers_and_sections(qtbot):
    page = attention_page_module.AttentionPage()
    qtbot.addWidget(page)

    assert page is not None
    assert attention_page_module.ATTENTION_MODULES
    assert page._build_ui.__module__.endswith("attention_page_sections")
    assert page._build_modules_panel.__module__.endswith(
        "attention_page_sections"
    )
    assert page._build_combination_panel.__module__.endswith(
        "attention_page_sections"
    )
    assert "se" in page._checkboxes
    assert page._combo_type.isEnabled() is False


def test_attention_page_write_saves_selected_modules(qtbot, monkeypatch):
    page = attention_page_module.AttentionPage()
    qtbot.addWidget(page)

    notifications = []
    monkeypatch.setattr(
        attention_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    monkeypatch.setattr(
        page._config,
        "save",
        lambda: None,
    )
    saved = {}
    monkeypatch.setattr(
        page._config,
        "set",
        lambda key, value: saved.update({key: value}),
    )

    monkeypatch.setitem(
        __import__("sys").modules,
        "yolov8.attention_modules.manager",
        type(
            "_ManagerModule",
            (),
            {"validate_attention_config": staticmethod(lambda cfg: (True, ""))},
        )(),
    )

    page._checkboxes["se"].setChecked(True)
    page._checkboxes["cbam"].setChecked(True)
    page._combo_mode_chk.setChecked(True)
    page._combo_type.setCurrentText("并行")
    page._fusion_combo.setCurrentText("相加")
    page._layer_edit.setText("4-6,8")

    page._on_write()

    assert saved["model.attention"]["modules"] == ["se", "cbam"]
    assert saved["model.attention"]["combination_type"] == "parallel"
    assert saved["model.attention"]["layers"] == [4, 5, 6, 8]
    assert notifications[-1][1] == "OK"


def test_attention_page_clear_resets_selection_and_config(qtbot, monkeypatch):
    page = attention_page_module.AttentionPage()
    qtbot.addWidget(page)

    notifications = []
    monkeypatch.setattr(
        attention_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    monkeypatch.setattr(page._config, "save", lambda: None)
    saved = {}
    monkeypatch.setattr(
        page._config,
        "set",
        lambda key, value: saved.update({key: value}),
    )

    page._checkboxes["se"].setChecked(True)
    page._combo_mode_chk.setChecked(True)
    page._validate_lbl.setText("Something")

    page._on_clear()

    assert all(not checkbox.isChecked() for checkbox in page._checkboxes.values())
    assert page._combo_mode_chk.isChecked() is False
    assert page._validate_lbl.text() == ""
    assert saved["model.attention"] == []
    assert notifications[-1][1] == "INFO"
