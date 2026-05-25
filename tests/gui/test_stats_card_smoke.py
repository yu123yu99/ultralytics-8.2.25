from yolov8.gui.widgets.stats_card import StatsCard


def test_stats_card_class_distribution_has_empty_state(qtbot):
    card = StatsCard()
    qtbot.addWidget(card)

    assert card._class_empty_title.text() == "等待检测结果"
    assert "开始推理" in card._class_empty_hint.text()
    assert not card._class_empty.isHidden()


def test_stats_card_class_empty_state_tracks_detection_rows(qtbot):
    card = StatsCard()
    qtbot.addWidget(card)

    card.update_stats({"fps": 12.5, "count": 3, "class_counts": {"person": 2, "car": 1}})

    assert card._class_empty.isHidden()
    assert set(card._class_rows) == {"person", "car"}
    assert card._cnt_box._value_label.text() == "3"  # type: ignore[attr-defined]

    card.update_stats({"fps": 0.0, "count": 0, "class_counts": {}})

    assert not card._class_empty.isHidden()
    assert card._class_rows == {}
    assert card._cnt_box._value_label.text() == "0"  # type: ignore[attr-defined]
