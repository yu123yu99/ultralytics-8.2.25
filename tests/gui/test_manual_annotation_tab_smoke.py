from pathlib import Path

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
