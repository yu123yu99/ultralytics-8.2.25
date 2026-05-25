from PySide6.QtGui import QPixmap

from yolov8.gui.widgets import track_page as track_page_module


def test_track_page_uses_extracted_helpers_and_sections(qtbot):
    page = track_page_module.TrackPage()
    qtbot.addWidget(page)

    assert page is not None
    assert track_page_module._TrackThread.__module__.endswith("track_page_helpers")
    assert page._build_ui.__module__.endswith("track_page_sections")
    assert page._tracker_combo.count() == 2


def test_track_page_support_matrix_visible(qtbot):
    page = track_page_module.TrackPage()
    qtbot.addWidget(page)

    assert page._support_table.rowCount() > 0
    assert "跟踪链" in page._support_summary_lbl.text()


def test_track_page_stats_update_refreshes_labels(qtbot):
    page = track_page_module.TrackPage()
    qtbot.addWidget(page)

    page._on_stats(
        {
            "fps": 28.5,
            "count": 4,
            "track_ids": [1, 2, 3, 4, 5],
            "tracker": "botsort",
        }
    )

    assert page._stat_fps.text() == "FPS: 28.5"
    assert "4" in page._stat_count.text()
    assert "[1, 2, 3, 4, 5]" in page._stat_ids.text()
    assert "botsort" in page._stat_type.text()


def test_track_page_finished_resets_button_and_status(qtbot, monkeypatch):
    notifications = []
    monkeypatch.setattr(
        track_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = track_page_module.TrackPage()
    qtbot.addWidget(page)
    page._btn_run.setText("停止跟踪")
    page._video_lbl.setPixmap(QPixmap(10, 10))

    page._on_finished()

    assert notifications[-1][1] == "INFO"


def test_track_page_disables_button_for_classification_model(qtbot, monkeypatch):
    class _DummyConfig:
        def get_model_path(self, default="yolov8/weights/yolov8n.pt"):
            return "yolov8/weights/yolov8n-cls.pt"

    monkeypatch.setattr(track_page_module, "GUIConfigManager", lambda: _DummyConfig())

    page = track_page_module.TrackPage()
    qtbot.addWidget(page)

    assert page._btn_run.isEnabled() is False
    assert "图像分类" in page._btn_run.toolTip()


def test_track_page_enables_button_for_external_yolox_runtime(qtbot, monkeypatch, tmp_path):
    runtime_dir = tmp_path / "yolox"
    (runtime_dir / "tools").mkdir(parents=True)
    (runtime_dir / "tools" / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "tools" / "eval.py").write_text("print('eval')\n", encoding="utf-8")
    (runtime_dir / "tools" / "demo.py").write_text("print('predict')\n", encoding="utf-8")
    (runtime_dir / "tools" / "export_onnx.py").write_text("print('export')\n", encoding="utf-8")
    (runtime_dir / "tools" / "export_torchscript.py").write_text("print('export ts')\n", encoding="utf-8")

    class _DummyConfig:
        def get_model_path(self, default="yolov8/weights/yolov8n.pt"):
            return "weights/yolox_s.pth"

        def get(self, key: str, default=None):
            if key == "ecosystem_runtime.yolox.root":
                return str(runtime_dir)
            return default

    monkeypatch.setattr(track_page_module, "GUIConfigManager", lambda: _DummyConfig())

    page = track_page_module.TrackPage()
    qtbot.addWidget(page)

    assert page._btn_run.isEnabled() is True
    assert page._btn_run.toolTip() == ""


def test_track_page_enables_button_for_legacy_segment_runtime(qtbot, monkeypatch, tmp_path):
    runtime_dir = tmp_path / "yolov5"
    (runtime_dir / "segment").mkdir(parents=True)
    (runtime_dir / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "val.py").write_text("print('val')\n", encoding="utf-8")
    (runtime_dir / "export.py").write_text("print('export')\n", encoding="utf-8")
    (runtime_dir / "segment" / "train.py").write_text("print('seg train')\n", encoding="utf-8")
    (runtime_dir / "segment" / "val.py").write_text("print('seg val')\n", encoding="utf-8")
    (runtime_dir / "segment" / "predict.py").write_text("print('seg predict')\n", encoding="utf-8")

    class _DummyConfig:
        def get_model_path(self, default="yolov8/weights/yolov8n.pt"):
            return "weights/yolov5n-seg.pt"

        def get(self, key: str, default=None):
            if key == "legacy_runtime.yolov5.root":
                return str(runtime_dir)
            return default

    monkeypatch.setattr(track_page_module, "GUIConfigManager", lambda: _DummyConfig())

    page = track_page_module.TrackPage()
    qtbot.addWidget(page)

    assert page._btn_run.isEnabled() is True
    assert page._btn_run.toolTip() == ""
