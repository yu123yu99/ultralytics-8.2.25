from pathlib import Path

from yolov8.gui.widgets.class_filter_card import ClassFilterCard


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_class_filter_card_status_tracks_selection(qtbot):
    card = ClassFilterCard()
    qtbot.addWidget(card)

    assert card._filter_chip.text() == "全部类别"
    assert card._filter_chip.property("status") == "all"
    assert card._source_label.text() == "当前类别源：COCO 默认"
    assert card.selected_ids() is None

    card._select_none()
    assert card._filter_chip.text() == "未选择"
    assert card._filter_chip.property("status") == "none"
    assert card.selected_ids() == []

    card._select_all()
    assert card._filter_chip.text() == "全部类别"
    assert card._filter_chip.property("status") == "all"
    assert card.selected_ids() is None


def test_class_filter_card_model_names_update_source_and_translation(qtbot):
    card = ClassFilterCard()
    qtbot.addWidget(card)
    stale_checkboxes = list(card._checkboxes.values())

    card.load_names({0: "person", 9: "traffic light", 99: "custom class"})

    assert all(checkbox.isHidden() for checkbox in stale_checkboxes)
    assert card._source_label.text() == "当前类别源：模型同步"
    assert card._filter_chip.text() == "全部类别"
    assert "人" in card._checkboxes[0].text()
    assert "红绿灯" in card._checkboxes[9].text()
    assert "custom class" in card._checkboxes[99].text()


def test_class_filter_card_search_filters_long_list_without_changing_selection(qtbot):
    card = ClassFilterCard()
    qtbot.addWidget(card)
    card.load_names({0: "person", 2: "car", 99: "custom class"})

    card._checkboxes[2].setChecked(False)
    card._search_edit.setText("custom")

    assert card._checkboxes[99].isHidden() is False
    assert card._checkboxes[0].isHidden() is True
    assert card._checkboxes[2].isHidden() is True
    assert card.selected_ids() == [0, 99]

    card._search_edit.clear()

    assert all(not checkbox.isHidden() for checkbox in card._checkboxes.values())
    assert card.selected_ids() == [0, 99]


def test_class_filter_card_styles_are_owned_by_both_themes(qtbot):
    card = ClassFilterCard()
    qtbot.addWidget(card)

    assert card._count_label.objectName() == "ClassFilterCount"
    assert card._source_label.objectName() == "ClassFilterSource"
    assert card._search_edit.objectName() == "ClassFilterSearch"
    assert all(
        checkbox.objectName() == "ClassFilterCheckBox"
        for checkbox in card._checkboxes.values()
    )

    source = (
        PROJECT_ROOT / "yolov8" / "gui" / "widgets" / "class_filter_card.py"
    ).read_text(encoding="utf-8")
    assert ".setStyleSheet(" not in source

    required_selectors = (
        "QLabel#ClassFilterStatusChip",
        'QLabel#ClassFilterStatusChip[status="filtered"]',
        "QLabel#ClassFilterCount",
        "QLineEdit#ClassFilterSearch",
        "QScrollArea#ClassFilterScroll",
        "QCheckBox#ClassFilterCheckBox",
    )
    for theme_name in ("command_center.qss", "command_center_light.qss"):
        qss = (
            PROJECT_ROOT / "yolov8" / "gui" / "styles" / theme_name
        ).read_text(encoding="utf-8")
        for selector in required_selectors:
            assert selector in qss
