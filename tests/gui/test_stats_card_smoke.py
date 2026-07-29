from pathlib import Path

from yolov8.gui.widgets import stats_card as stats_card_module


PROJECT_ROOT = Path(__file__).resolve().parents[2]
StatsCard = stats_card_module.StatsCard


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
    stale_rows = [row[0] for row in card._class_rows.values()]

    card.update_stats({"fps": 0.0, "count": 0, "class_counts": {}})

    assert all(row.isHidden() for row in stale_rows)
    assert not card._class_empty.isHidden()
    assert card._class_rows == {}
    assert card._cnt_box._value_label.text() == "0"  # type: ignore[attr-defined]


def test_stats_card_uses_configured_history_and_theme_roles(qtbot, monkeypatch):
    monkeypatch.setattr(
        stats_card_module,
        "get_gui_int_default",
        lambda key: 24 if key == "stats_card.fps_history_size" else None,
        raising=False,
    )
    card = StatsCard()
    qtbot.addWidget(card)
    card.update_stats({"fps": 12.5, "count": 2, "class_counts": {"person": 2}})

    assert card._fps_chart.objectName() == "StatsFpsChart"
    assert card._fps_chart._data.maxlen == 24
    assert card._class_empty_title.objectName() == "StatsClassEmptyTitle"
    assert card._class_empty_hint.objectName() == "StatsClassEmptyHint"
    _, name_label, _, count_label = card._class_rows["person"]
    assert name_label.objectName() == "StatsClassRowName"
    assert count_label.objectName() == "StatsClassRowCount"

    source = (
        PROJECT_ROOT / "yolov8" / "gui" / "widgets" / "stats_card.py"
    ).read_text(encoding="utf-8")
    assert ".setStyleSheet(" not in source
    assert "#00E5FF" not in source

    for theme_name in ("command_center.qss", "command_center_light.qss"):
        qss = (
            PROJECT_ROOT / "yolov8" / "gui" / "styles" / theme_name
        ).read_text(encoding="utf-8")
        fps_block = qss[qss.index("QWidget#StatsFpsChart") :]
        for property_name in (
            "qproperty-chartBackground",
            "qproperty-chartLine",
            "qproperty-chartFill",
            "qproperty-chartValueText",
            "qproperty-chartLabelText",
        ):
            assert property_name in fps_block


def test_stats_card_light_empty_state_has_no_dark_surface_tokens():
    qss = (
        PROJECT_ROOT / "yolov8" / "gui" / "styles" / "command_center_light.qss"
    ).read_text(encoding="utf-8")
    section = qss[qss.index("QFrame#StatsClassEmpty") : qss.index("/* ToastNotification")]

    assert "rgba(15, 23, 42" not in section
    assert "#CBD5E1" not in section
