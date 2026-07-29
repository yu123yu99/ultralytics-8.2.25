from pathlib import Path

from PySide6.QtWidgets import QLabel

from yolov8.gui.widgets import chart_card as chart_card_module


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class _LightChartConfig:
    _VALUES = {
        "gui.chart.light.train_loss_color": "#0066CC",
        "gui.chart.light.val_loss_color": "#2E7D32",
        "gui.chart.light.plot_bg_color": "#FFFFFF",
        "gui.chart.light.text_color": "#4B5563",
    }

    def get_theme(self):
        return "light"

    def get(self, key, default=None):
        return self._VALUES.get(key, default)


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


def test_chart_card_reads_theme_palette_without_python_color_fallbacks(qtbot):
    card = chart_card_module.ChartCard(config=_LightChartConfig())
    qtbot.addWidget(card)

    assert card._chart_palette == {
        "train_loss_color": "#0066CC",
        "val_loss_color": "#2E7D32",
        "plot_bg_color": "#FFFFFF",
        "text_color": "#4B5563",
    }

    source = (
        PROJECT_ROOT / "yolov8" / "gui" / "widgets" / "chart_card.py"
    ).read_text(encoding="utf-8")
    for color in ("#00E5FF", "#39FF14", "#080B14", "#4B5563"):
        assert color not in source


def test_chart_card_light_empty_state_has_no_dark_surface_tokens():
    qss = (
        PROJECT_ROOT / "yolov8" / "gui" / "styles" / "command_center_light.qss"
    ).read_text(encoding="utf-8")
    section = qss[qss.index("QFrame#ChartEmptyPanel") : qss.index("/* ChartCard 状态芯片")]

    assert "rgba(15, 23, 42" not in section
    assert "#CBD5E1" not in section
