from yolov8.gui.widgets import quantize_page as quantize_page_module


def test_quantize_page_uses_extracted_helpers_and_sections(qtbot):
    page = quantize_page_module.QuantizePage()
    qtbot.addWidget(page)

    assert page is not None
    assert quantize_page_module._QuantizeThread.__module__.endswith(
        "quantize_page_helpers"
    )
    assert page._build_ui.__module__.endswith("quantize_page_sections")
    assert page._build_controls_panel.__module__.endswith(
        "quantize_page_sections"
    )
    assert page._build_result_panel.__module__.endswith(
        "quantize_page_sections"
    )
    assert page._btn.text() == "开始量化"


def test_quantize_page_result_updates_labels(qtbot, monkeypatch, tmp_path):
    page = quantize_page_module.QuantizePage()
    qtbot.addWidget(page)

    notifications = []
    monkeypatch.setattr(
        quantize_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    out_file = tmp_path / "model-int8.engine"
    out_file.write_bytes(b"1234567890")

    page._on_result(str(out_file))

    assert page._out_path_lbl.text() == str(out_file)
    assert page._btn_open.isEnabled() is True
    assert "文件大小:" in page._size_lbl.text()
    assert notifications[-1][1] == "OK"


def test_quantize_page_hybrid_metrics_updates_summary(qtbot, monkeypatch):
    page = quantize_page_module.QuantizePage()
    qtbot.addWidget(page)

    notifications = []
    monkeypatch.setattr(
        quantize_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page._on_hybrid_metrics(
        {
            "fp16_layers": 12,
            "int8_layers": 34,
            "total_layers": 46,
            "expected_speedup": 1.8,
            "precision_loss": 0.0123,
        }
    )

    assert "FP16 层: 12" in page._size_lbl.text()
    assert "INT8 层: 34" in page._size_lbl.text()
    assert notifications[-1][1] == "OK"
