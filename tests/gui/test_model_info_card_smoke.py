from yolov8.gui.widgets.model_info_card import ModelInfoCard


def test_model_info_card_has_status_and_class_empty_state(qtbot):
    card = ModelInfoCard()
    qtbot.addWidget(card)

    assert card._status_chip.text() in {"模型可用", "模型缺失", "待检查"}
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
