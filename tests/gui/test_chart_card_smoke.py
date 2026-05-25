from PySide6.QtWidgets import QLabel

from yolov8.gui.widgets import chart_card as chart_card_module


def test_chart_card_has_empty_state_before_training(qtbot):
    card = chart_card_module.ChartCard()
    qtbot.addWidget(card)

    empty_title = card._empty_panel.findChild(QLabel, "ChartEmptyTitle")
    assert empty_title is not None
    assert card._status_chip.text() in {"待训练", "缺少依赖"}

    if chart_card_module._PG_AVAILABLE:
        assert card._chart_stack.currentWidget() is card._empty_panel
        assert empty_title.text() == "等待训练数据"
    else:
        assert empty_title.text() == "曲线组件不可用"


def test_chart_card_switches_between_empty_and_plot_states(qtbot):
    card = chart_card_module.ChartCard()
    qtbot.addWidget(card)

    card.append_point(1.0, 1.2)

    if not chart_card_module._PG_AVAILABLE:
        assert card._train_data == []
        assert card._status_chip.text() == "缺少依赖"
        return

    assert card._train_data == [1.0]
    assert card._val_data == [1.2]
    assert card._chart_stack.currentWidget() is card._plot_widget
    assert card._status_chip.text() == "训练中"

    card.reset()

    assert card._train_data == []
    assert card._val_data == []
    assert card._chart_stack.currentWidget() is card._empty_panel
    assert card._status_chip.text() == "待训练"
