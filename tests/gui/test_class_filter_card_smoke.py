from yolov8.gui.widgets.class_filter_card import ClassFilterCard


def test_class_filter_card_status_tracks_selection(qtbot):
    card = ClassFilterCard()
    qtbot.addWidget(card)

    assert card._filter_chip.text() == "全部类别"
    assert card._source_label.text() == "当前类别源：COCO 默认"
    assert card.selected_ids() is None

    card._select_none()
    assert card._filter_chip.text() == "未选择"
    assert card.selected_ids() == []

    card._select_all()
    assert card._filter_chip.text() == "全部类别"
    assert card.selected_ids() is None


def test_class_filter_card_model_names_update_source_and_translation(qtbot):
    card = ClassFilterCard()
    qtbot.addWidget(card)

    card.load_names({0: "person", 9: "traffic light", 99: "custom class"})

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
