from PySide6.QtCore import Qt

from yolov8.gui.widgets import export_page as export_page_module


def test_export_page_uses_extracted_helpers_and_sections(qtbot):
    page = export_page_module.ExportPage()
    qtbot.addWidget(page)

    assert page is not None
    assert export_page_module._ExportThread.__module__.endswith(
        "export_page_helpers"
    )
    assert page._build_ui.__module__.endswith("export_page_sections")


def test_export_page_support_matrix_visible(qtbot):
    page = export_page_module.ExportPage()
    qtbot.addWidget(page)

    assert page._support_table.rowCount() > 0
    assert "导出链" in page._support_summary_lbl.text()


def test_export_page_result_updates_labels(qtbot, monkeypatch, tmp_path):
    page = export_page_module.ExportPage()
    qtbot.addWidget(page)

    notifications = []
    monkeypatch.setattr(
        export_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    out_file = tmp_path / "demo.onnx"
    out_file.write_bytes(b"1234567890")

    page._on_result(str(out_file))

    assert page._result_path_lbl.text() == str(out_file)
    assert page._btn_open.isEnabled() is True
    assert "MB" in page._result_size_lbl.text()
    assert notifications[-1][1] == "OK"


def test_export_page_disables_button_for_sam_model(qtbot, monkeypatch):
    class _DummyConfig:
        def get_model_path(self, default="yolov8/weights/yolov8n.pt"):
            return "yolov8/weights/mobile_sam.pt"

    monkeypatch.setattr(export_page_module, "GUIConfigManager", lambda: _DummyConfig())

    page = export_page_module.ExportPage()
    qtbot.addWidget(page)

    assert page._btn_export.isEnabled() is False
    assert "导出" in page._btn_export.toolTip()


def test_export_page_switches_legacy_classify_export_state_by_format(qtbot, monkeypatch, tmp_path):
    runtime_dir = tmp_path / "yolov5"
    (runtime_dir / "classify").mkdir(parents=True)
    (runtime_dir / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "val.py").write_text("print('val')\n", encoding="utf-8")
    (runtime_dir / "export.py").write_text("print('export')\n", encoding="utf-8")
    (runtime_dir / "classify" / "train.py").write_text("print('cls train')\n", encoding="utf-8")
    (runtime_dir / "classify" / "val.py").write_text("print('cls val')\n", encoding="utf-8")
    (runtime_dir / "classify" / "predict.py").write_text("print('cls predict')\n", encoding="utf-8")

    class _DummyConfig:
        def get_model_path(self, default="yolov8/weights/yolov8n.pt"):
            return "weights/yolov5n-cls.pt"

        def get(self, key: str, default=None):
            if key == "legacy_runtime.yolov5.root":
                return str(runtime_dir)
            return default

    monkeypatch.setattr(export_page_module, "GUIConfigManager", lambda: _DummyConfig())

    page = export_page_module.ExportPage()
    qtbot.addWidget(page)

    assert page._fmt_combo.currentText().lower() == "onnx"
    assert page._btn_export.isEnabled() is True

    page._fmt_combo.setCurrentText("openvino")

    assert page._fmt_combo.currentText().lower() == "onnx"
    assert page._btn_export.isEnabled() is True
    assert page._btn_export.toolTip() == ""


def test_export_page_enables_button_for_external_yolox_runtime(qtbot, monkeypatch, tmp_path):
    runtime_dir = tmp_path / "yolox"
    (runtime_dir / "tools").mkdir(parents=True)
    (runtime_dir / "tools" / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "tools" / "eval.py").write_text("print('eval')\n", encoding="utf-8")
    (runtime_dir / "tools" / "demo.py").write_text("print('predict')\n", encoding="utf-8")
    (runtime_dir / "tools" / "export_onnx.py").write_text("print('export onnx')\n", encoding="utf-8")
    (runtime_dir / "tools" / "export_torchscript.py").write_text("print('export ts')\n", encoding="utf-8")

    class _DummyConfig:
        def get_model_path(self, default="yolov8/weights/yolov8n.pt"):
            return "weights/yolox_s.pth"

        def get(self, key: str, default=None):
            if key == "ecosystem_runtime.yolox.root":
                return str(runtime_dir)
            return default

    monkeypatch.setattr(export_page_module, "GUIConfigManager", lambda: _DummyConfig())

    page = export_page_module.ExportPage()
    qtbot.addWidget(page)

    assert page._btn_export.isEnabled() is True
    assert page._btn_export.toolTip() == ""


def test_export_page_switches_ppyoloe_export_state_by_format(qtbot, monkeypatch, tmp_path):
    runtime_dir = tmp_path / "ppyoloe"
    (runtime_dir / "tools").mkdir(parents=True)
    (runtime_dir / "configs" / "ppyoloe").mkdir(parents=True)
    (runtime_dir / "tools" / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "tools" / "eval.py").write_text("print('eval')\n", encoding="utf-8")
    (runtime_dir / "tools" / "infer.py").write_text("print('infer')\n", encoding="utf-8")
    (runtime_dir / "tools" / "export_model.py").write_text("print('export')\n", encoding="utf-8")
    (runtime_dir / "configs" / "ppyoloe" / "ppyoloe_plus_crn_s_80e_coco.yml").write_text(
        "_BASE_: []\n",
        encoding="utf-8",
    )

    class _DummyConfig:
        def get_model_path(self, default="yolov8/weights/yolov8n.pt"):
            return "weights/ppyoloe_plus_crn_s_80e_coco.pdparams"

        def get(self, key: str, default=None):
            if key == "ecosystem_runtime.ppyoloe.root":
                return str(runtime_dir)
            return default

    monkeypatch.setattr(export_page_module, "GUIConfigManager", lambda: _DummyConfig())
    monkeypatch.setattr(
        export_page_module,
        "ecosystem_export_bridge_ready",
        lambda *args, **kwargs: kwargs.get("export_format", "onnx") == "onnx",
    )
    monkeypatch.setattr(
        export_page_module,
        "build_ecosystem_export_reason",
        lambda *args, **kwargs: ""
        if kwargs.get("export_format", "onnx") == "onnx"
        else "仅支持导出 onnx",
    )

    page = export_page_module.ExportPage()
    qtbot.addWidget(page)

    assert page._fmt_combo.currentText().lower() == "onnx"
    assert page._btn_export.isEnabled() is True

    page._fmt_combo.setCurrentText("torchscript")

    assert page._btn_export.isEnabled() is False


def test_export_page_disables_ppyoloe_export_when_paddle2onnx_unavailable(qtbot, monkeypatch, tmp_path):
    runtime_dir = tmp_path / "ppyoloe"
    (runtime_dir / "tools").mkdir(parents=True)
    (runtime_dir / "configs" / "ppyoloe").mkdir(parents=True)
    (runtime_dir / "tools" / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "tools" / "eval.py").write_text("print('eval')\n", encoding="utf-8")
    (runtime_dir / "tools" / "infer.py").write_text("print('infer')\n", encoding="utf-8")
    (runtime_dir / "tools" / "export_model.py").write_text("print('export')\n", encoding="utf-8")
    (runtime_dir / "configs" / "ppyoloe" / "ppyoloe_plus_crn_s_80e_coco.yml").write_text(
        "_BASE_: []\n",
        encoding="utf-8",
    )

    class _DummyConfig:
        def get_model_path(self, default="yolov8/weights/yolov8n.pt"):
            return "weights/ppyoloe_plus_crn_s_80e_coco.pdparams"

        def get(self, key: str, default=None):
            if key == "ecosystem_runtime.ppyoloe.root":
                return str(runtime_dir)
            return default

    monkeypatch.setattr(export_page_module, "GUIConfigManager", lambda: _DummyConfig())
    monkeypatch.setattr(export_page_module, "ecosystem_export_bridge_ready", lambda *args, **kwargs: False)
    monkeypatch.setattr(
        export_page_module,
        "build_ecosystem_export_reason",
        lambda *args, **kwargs: "当前环境中的 paddle2onnx 动态库不可用",
    )

    page = export_page_module.ExportPage()
    qtbot.addWidget(page)

    assert page._btn_export.isEnabled() is False
    assert "paddle2onnx" in page._btn_export.toolTip()


def test_export_page_enables_ppyoloe_native_bundle_when_onnx_unavailable(qtbot, monkeypatch, tmp_path):
    runtime_dir = tmp_path / "ppyoloe"
    (runtime_dir / "tools").mkdir(parents=True)
    (runtime_dir / "configs" / "ppyoloe").mkdir(parents=True)
    (runtime_dir / "tools" / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "tools" / "eval.py").write_text("print('eval')\n", encoding="utf-8")
    (runtime_dir / "tools" / "infer.py").write_text("print('infer')\n", encoding="utf-8")
    (runtime_dir / "tools" / "export_model.py").write_text("print('export')\n", encoding="utf-8")
    (runtime_dir / "configs" / "ppyoloe" / "ppyoloe_plus_crn_s_80e_coco.yml").write_text(
        "_BASE_: []\n",
        encoding="utf-8",
    )

    class _DummyConfig:
        def get_model_path(self, default="yolov8/weights/yolov8n.pt"):
            return "weights/ppyoloe_plus_crn_s_80e_coco.pdparams"

        def get(self, key: str, default=None):
            if key == "ecosystem_runtime.ppyoloe.root":
                return str(runtime_dir)
            return default

    monkeypatch.setattr(export_page_module, "GUIConfigManager", lambda: _DummyConfig())
    monkeypatch.setattr(
        export_page_module,
        "ecosystem_export_bridge_ready",
        lambda *args, **kwargs: kwargs.get("export_format", "onnx") == "native_bundle",
    )
    monkeypatch.setattr(
        export_page_module,
        "build_ecosystem_export_reason",
        lambda *args, **kwargs: ""
        if kwargs.get("export_format", "onnx") == "native_bundle"
        else "当前环境中的 paddle2onnx 动态库不可用",
    )

    page = export_page_module.ExportPage()
    qtbot.addWidget(page)

    assert page._fmt_combo.currentText().lower() == "native_bundle"
    assert page._btn_export.isEnabled() is True


def test_export_page_enables_yolov4_native_bundle(qtbot, monkeypatch, tmp_path):
    runtime_dir = tmp_path / "yolov4"
    (runtime_dir / "cfg").mkdir(parents=True)
    (runtime_dir / "data").mkdir(parents=True)
    (runtime_dir / "darknet.exe").write_text("binary\n", encoding="utf-8")
    (runtime_dir / "cfg" / "yolov4.cfg").write_text("[net]\nwidth=416\nheight=416\n", encoding="utf-8")
    (runtime_dir / "data" / "coco.names").write_text("object\n", encoding="utf-8")

    class _DummyConfig:
        def get_model_path(self, default="yolov8/weights/yolov8n.pt"):
            return "weights/yolov4.weights"

        def get(self, key: str, default=None):
            if key == "ecosystem_runtime.yolov4.root":
                return str(runtime_dir)
            return default

    monkeypatch.setattr(export_page_module, "GUIConfigManager", lambda: _DummyConfig())
    monkeypatch.setattr(
        export_page_module,
        "ecosystem_export_bridge_ready",
        lambda *args, **kwargs: kwargs.get("export_format", "onnx") == "native_bundle",
    )
    monkeypatch.setattr(
        export_page_module,
        "build_ecosystem_export_reason",
        lambda *args, **kwargs: ""
        if kwargs.get("export_format", "onnx") == "native_bundle"
        else "当前仅支持导出 native_bundle 原生交付包",
    )

    page = export_page_module.ExportPage()
    qtbot.addWidget(page)

    assert page._fmt_combo.currentText().lower() == "native_bundle"
    assert page._btn_export.isEnabled() is True


def test_export_page_auto_switches_legacy_export_format_back_to_onnx(qtbot, monkeypatch, tmp_path):
    runtime_dir = tmp_path / "yolov5"
    (runtime_dir / "classify").mkdir(parents=True)
    (runtime_dir / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "val.py").write_text("print('val')\n", encoding="utf-8")
    (runtime_dir / "export.py").write_text("print('export')\n", encoding="utf-8")
    (runtime_dir / "classify" / "train.py").write_text("print('cls train')\n", encoding="utf-8")
    (runtime_dir / "classify" / "val.py").write_text("print('cls val')\n", encoding="utf-8")
    (runtime_dir / "classify" / "predict.py").write_text("print('cls predict')\n", encoding="utf-8")

    class _DummyConfig:
        def get_model_path(self, default="yolov8/weights/yolov8n.pt"):
            return "weights/yolov5n-cls.pt"

        def get(self, key: str, default=None):
            if key == "legacy_runtime.yolov5.root":
                return str(runtime_dir)
            return default

    monkeypatch.setattr(export_page_module, "GUIConfigManager", lambda: _DummyConfig())

    page = export_page_module.ExportPage()
    qtbot.addWidget(page)

    page._fmt_combo.setCurrentText("openvino")
    page._refresh_model_capability_state()

    assert page._fmt_combo.currentText().lower() == "onnx"
    assert page._btn_export.isEnabled() is True


def test_export_page_disables_openvino_when_runtime_missing(qtbot, monkeypatch):
    class _DummyConfig:
        def get_model_path(self, default="yolov8/weights/yolov8n.pt"):
            return "yolov8/weights/yolov8n.pt"

        def get(self, key: str, default=None):
            return default

    monkeypatch.setattr(export_page_module, "GUIConfigManager", lambda: _DummyConfig())
    monkeypatch.setattr(export_page_module, "is_openvino_available", lambda: False)
    monkeypatch.setattr(
        export_page_module,
        "build_openvino_unavailable_hint",
        lambda: "当前环境未安装 OpenVINO",
    )

    page = export_page_module.ExportPage()
    qtbot.addWidget(page)

    page._fmt_combo.setCurrentText("openvino")
    page._refresh_model_capability_state()

    assert page._fmt_combo.currentText().lower() == "openvino"
    assert page._btn_export.isEnabled() is False
    assert "OpenVINO" in page._btn_export.toolTip()

    openvino_index = page._fmt_combo.findText("openvino")
    openvino_item = page._fmt_combo.model().item(openvino_index)
    assert openvino_item.isEnabled() is False
    assert "OpenVINO" in openvino_item.toolTip()
    assert "OpenVINO" in openvino_item.data(Qt.ItemDataRole.ToolTipRole)
