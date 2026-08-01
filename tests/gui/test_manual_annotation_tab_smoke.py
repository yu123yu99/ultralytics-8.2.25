from pathlib import Path
from types import SimpleNamespace

import numpy as np

from PySide6.QtGui import QPixmap
from PySide6.QtCore import QRectF

from yolov8.gui.widgets import manual_annotation_tab as manual_annotation_tab_module


def test_manual_annotation_tab_uses_extracted_helpers_and_sections(qtbot):
    page = manual_annotation_tab_module.ManualAnnotationTab()
    qtbot.addWidget(page)

    assert page is not None
    assert manual_annotation_tab_module.AnnotationCanvas.__module__.endswith(
        "manual_annotation_tab_helpers"
    )
    assert page.init_ui.__module__.endswith("manual_annotation_tab_sections")
    assert page.combo_classes.count() == 1
    assert page.lbl_current_img.text() == "未加载图片"


def test_manual_annotation_tab_open_directory_loads_images_and_classes(qtbot, tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    pixmap = QPixmap(64, 48)
    pixmap.fill()
    pixmap.save(str(image_dir / "sample.jpg"))
    (image_dir / "classes.txt").write_text("person\nhelmet\n", encoding="utf-8")

    page = manual_annotation_tab_module.ManualAnnotationTab()
    qtbot.addWidget(page)
    page.open_directory(str(image_dir))

    assert page.list_images.count() == 1
    assert page.combo_classes.count() == 2
    assert page.list_images.currentRow() == 0
    assert "图片: images" in page.lbl_dir_info.text()


def test_manual_annotation_tab_save_label_writes_yolo_format(qtbot, tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    pixmap = QPixmap(100, 80)
    pixmap.fill()
    pixmap.save(str(image_dir / "frame.jpg"))

    page = manual_annotation_tab_module.ManualAnnotationTab()
    qtbot.addWidget(page)
    page.open_directory(str(image_dir))
    page.canvas.boxes = [(0, "目标", QRectF(30, 20, 40, 40))]

    page.on_save_label()

    label_path = Path(page.label_dir) / "frame.txt"
    assert label_path.exists()
    assert label_path.read_text(encoding="utf-8").strip() == "0 0.500000 0.500000 0.400000 0.500000"


def test_manual_annotation_tab_reports_label_write_failure(qtbot, tmp_path, monkeypatch):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    pixmap = QPixmap(20, 20)
    pixmap.fill()
    pixmap.save(str(image_dir / "frame.jpg"))
    page = manual_annotation_tab_module.ManualAnnotationTab()
    qtbot.addWidget(page)
    page.open_directory(str(image_dir))
    page.canvas.boxes = [(0, "target", QRectF(1, 1, 5, 5))]
    errors = []
    monkeypatch.setattr(
        manual_annotation_tab_module.QMessageBox,
        "critical",
        lambda _parent, title, message: errors.append((title, message)),
    )
    monkeypatch.setattr("builtins.open", lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("read-only")))

    page.on_save_label()

    assert errors and "read-only" in errors[0][1]


def test_manual_smart_annotation_uses_backend_policy_and_releases(
    qtbot,
    monkeypatch,
    tmp_path,
) -> None:
    from yolov8.core import raw_inference_runtime as runtime_module

    image_dir = tmp_path / "images"
    image_dir.mkdir()
    pixmap = QPixmap(100, 80)
    pixmap.fill()
    pixmap.save(str(image_dir / "frame.jpg"))
    state = SimpleNamespace(load_calls=[], predict_calls=[], released=False)

    class FakeTensor:
        def __init__(self, values, scalar=None) -> None:
            self.values = np.asarray(values)
            self.scalar = scalar

        def __getitem__(self, _index):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.values

        def item(self):
            return self.scalar

    class FakeRuntime:
        names = {0: "person"}

        def __init__(self, _config) -> None:
            pass

        def load(self, model_path=None) -> None:
            state.load_calls.append(model_path)

        def predict(self, source, **kwargs):
            state.predict_calls.append((source, kwargs))
            box = SimpleNamespace(
                xywh=FakeTensor([50.0, 40.0, 20.0, 10.0]),
                cls=FakeTensor([0], scalar=0),
            )
            return [SimpleNamespace(boxes=[box])]

        def release(self) -> None:
            state.released = True

    monkeypatch.setattr(runtime_module, "RawInferenceRuntime", FakeRuntime)
    page = manual_annotation_tab_module.ManualAnnotationTab()
    qtbot.addWidget(page)
    page.open_directory(str(image_dir))

    page.on_smart_annotate()

    assert state.load_calls == [None]
    assert state.released is True
    assert len(state.predict_calls) == 1
    assert page.classes == ["目标", "person"]
    assert len(page.canvas.boxes) == 1
