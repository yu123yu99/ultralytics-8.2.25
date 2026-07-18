from pathlib import Path

from PySide6.QtWidgets import QLabel

from yolov8.gui.widgets.model_info_card import ModelInfoCard


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_model_info_card_has_status_and_class_empty_state(qtbot):
    card = ModelInfoCard()
    qtbot.addWidget(card)

    assert card._status_chip.text() in {"模型可用", "模型缺失", "待检查"}
    assert card._status_chip.property("status") in {"available", "missing", "checking"}
    assert card._classes_title.text() == "类别摘要"
    assert card._classes_label.text() == "推理开始后显示模型类别摘要"
    assert card._rows["class_count"].text() == "待推理"


def test_model_info_card_class_summary_updates_from_stats(qtbot):
    card = ModelInfoCard()
    qtbot.addWidget(card)

    card.update_from_stats({0: "ignored"})
    assert card._rows["class_count"].text() == "待推理"

    card.update_from_stats(
        {
            "model_names": {
                0: "person",
                1: "car",
                2: "traffic light",
            }
        }
    )

    assert card._rows["class_count"].text() == "3"
    assert "person" in card._classes_label.text()
    assert "traffic light" in card._classes_label.text()
    assert card._status_chip.text() == "类别就绪"
    assert card._status_chip.property("status") == "ready"


def test_model_info_card_refreshes_summary_when_names_change_at_same_count(qtbot):
    card = ModelInfoCard()
    qtbot.addWidget(card)

    card.update_from_stats({"model_names": {0: "person", 1: "car"}})
    first_summary = card._classes_label.text()

    card.update_from_stats({"model_names": {0: "bicycle", 1: "bus"}})

    assert card._rows["class_count"].text() == "2"
    assert card._classes_label.text() != first_summary
    assert "bicycle" in card._classes_label.text()


def test_model_info_card_styles_are_owned_by_both_themes(qtbot):
    card = ModelInfoCard()
    qtbot.addWidget(card)

    assert card._status_chip.objectName() == "ModelInfoStatusChip"
    assert card._classes_panel.objectName() == "ModelClassesPanel"
    assert len(card.findChildren(QLabel, "ModelInfoFieldName")) == 4
    assert all(label.objectName() == "ModelInfoFieldValue" for label in card._rows.values())

    source = (
        PROJECT_ROOT / "yolov8" / "gui" / "widgets" / "model_info_card.py"
    ).read_text(encoding="utf-8")
    assert ".setStyleSheet(" not in source

    required_selectors = (
        "QLabel#ModelInfoStatusChip",
        'QLabel#ModelInfoStatusChip[status="ready"]',
        "QLabel#ModelInfoFieldName",
        "QFrame#ModelClassesPanel",
        "QLabel#ModelClassesTitle",
    )
    for theme_name in ("command_center.qss", "command_center_light.qss"):
        qss = (
            PROJECT_ROOT / "yolov8" / "gui" / "styles" / theme_name
        ).read_text(encoding="utf-8")
        for selector in required_selectors:
            assert selector in qss
