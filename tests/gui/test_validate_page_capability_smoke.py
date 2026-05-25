from yolov8.gui.widgets import validate_page as validate_page_module


def test_validate_page_disables_validate_button_for_sam_model(qtbot, monkeypatch):
    class _DummyConfig:
        def get(self, key: str, default=None):
            if key == "paths.data_config":
                return ""
            return default

        def get_model_path(self, default="yolov8/weights/yolov8n.pt"):
            return "yolov8/weights/mobile_sam.pt"

    monkeypatch.setattr(validate_page_module, "GUIConfigManager", lambda: _DummyConfig())
    monkeypatch.setattr(validate_page_module, "find_preferred_trained_model", lambda _cfg: "")

    page = validate_page_module.ValidatePage()
    qtbot.addWidget(page)

    assert page._btn_val.isEnabled() is False
    assert "SAM" in page._btn_val.toolTip()
