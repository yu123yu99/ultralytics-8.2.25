from __future__ import annotations

from collections.abc import Mapping

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QWidget

from yolov8.gui.main_window.dashboard_layout import DashboardLayoutSettings
from yolov8.gui.main_window.layout_manager import LayoutManager
from yolov8.gui.main_window.window_geometry import WindowGeometrySettings
from yolov8.gui.widgets.quick_action_panel import QuickActionPanel


LAYOUT_VALUES = {
    "gui.defaults.dashboard.wide_breakpoint_px": 1280,
    "gui.defaults.dashboard.compact_breakpoint_px": 720,
    "gui.defaults.dashboard.quick_actions_three_column_breakpoint_px": 1120,
    "gui.defaults.dashboard.quick_actions_two_column_breakpoint_px": 680,
    "gui.defaults.dashboard.video_card_min_width_px": 420,
    "gui.defaults.dashboard.video_card_min_height_px": 360,
    "gui.defaults.dashboard.grid_height_wide_px": 600,
    "gui.defaults.dashboard.grid_height_compact_px": 1120,
    "gui.defaults.dashboard.grid_height_single_px": 1900,
}
WINDOW_VALUES = {
    "gui.window_width": 1280,
    "gui.window_height": 800,
    "gui.window_min_width": 800,
    "gui.window_min_height": 480,
}


class _Config:
    def __init__(self, values: Mapping[str, object] | None = None) -> None:
        self._values = dict(LAYOUT_VALUES if values is None else values)

    def get(self, key: str, default=None):
        return self._values.get(key, default)


def _grid_position(layout, widget) -> tuple[int, int, int, int]:
    index = layout.indexOf(widget)
    assert index >= 0
    return layout.getItemPosition(index)


def test_dashboard_settings_validate_breakpoints_and_modes():
    settings = DashboardLayoutSettings.from_config(_Config())

    assert settings.dashboard_mode(1280) == "wide"
    assert settings.dashboard_mode(1279) == "compact"
    assert settings.dashboard_mode(720) == "compact"
    assert settings.dashboard_mode(719) == "single"
    assert settings.quick_action_columns(1120) == 3
    assert settings.quick_action_columns(1119) == 2
    assert settings.quick_action_columns(680) == 2
    assert settings.quick_action_columns(679) == 1


def test_window_geometry_fits_standard_and_high_dpi_viewports():
    settings = WindowGeometrySettings.from_config(_Config(WINDOW_VALUES))

    assert settings.fit_to_available(1920, 1040) == (1280, 800)
    assert settings.fit_to_available(1366, 728) == (1280, 728)
    assert settings.fit_to_available(1093, 614) == (1093, 614)
    assert settings.fit_to_available(911, 512) == (911, 512)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("gui.window_width", None),
        ("gui.window_height", False),
        ("gui.window_min_width", 1281),
        ("gui.window_min_height", 801),
    ],
)
def test_window_geometry_rejects_invalid_contract(key, value):
    values = dict(WINDOW_VALUES)
    values[key] = value

    with pytest.raises(ValueError):
        WindowGeometrySettings.from_config(_Config(values))


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("gui.defaults.dashboard.wide_breakpoint_px", None),
        ("gui.defaults.dashboard.wide_breakpoint_px", False),
        ("gui.defaults.dashboard.compact_breakpoint_px", 1280),
        ("gui.defaults.dashboard.quick_actions_two_column_breakpoint_px", 1120),
        ("gui.defaults.dashboard.video_card_min_height_px", 0),
        ("gui.defaults.dashboard.grid_height_compact_px", 600),
    ],
)
def test_dashboard_settings_reject_invalid_contract(key, value):
    values = dict(LAYOUT_VALUES)
    values[key] = value

    with pytest.raises(ValueError):
        DashboardLayoutSettings.from_config(_Config(values))


def test_quick_actions_reflow_without_losing_buttons(qtbot):
    settings = DashboardLayoutSettings.from_config(_Config())
    panel = QuickActionPanel(layout_settings=settings)
    qtbot.addWidget(panel)
    panel.show()

    for width, columns in ((1200, 3), (900, 2), (600, 1)):
        panel.resize(width, 600)
        qtbot.waitUntil(lambda expected=columns: panel.column_count == expected)
        positions = [
            _grid_position(panel._grid, button)[:2] for button in panel._ordered_buttons
        ]
        assert len(positions) == len(set(positions)) == len(panel._ordered_buttons)
        assert positions == [
            (index // columns, index % columns)
            for index in range(len(panel._ordered_buttons))
        ]
        assert all(button.isVisible() for button in panel._ordered_buttons)


def test_dashboard_reflows_all_cards_across_width_modes(qtbot):
    container = QWidget()
    qtbot.addWidget(container)
    manager = LayoutManager(container, config_manager=_Config())

    manager._update_dashboard_layout(1280, force=True)
    assert manager.dashboard_layout_mode == "wide"
    assert _grid_position(manager._grid, manager.video_card) == (0, 0, 1, 1)
    assert _grid_position(manager._grid, manager.hardware_card) == (0, 2, 2, 1)
    assert manager._grid_host.minimumHeight() == 600
    assert manager._grid_host.minimumSizeHint().width() <= 1280

    manager._update_dashboard_layout(1000)
    assert manager.dashboard_layout_mode == "compact"
    assert manager.video_card.minimumSize().width() == 420
    assert manager.video_card.minimumSize().height() == 360
    assert _grid_position(manager._grid, manager.video_card) == (0, 0, 1, 2)
    assert _grid_position(manager._grid, manager.stats_card) == (1, 0, 1, 1)
    assert _grid_position(manager._grid, manager.hardware_card) == (1, 1, 1, 1)
    assert _grid_position(manager._grid, manager.model_info_card) == (3, 1, 1, 1)
    assert manager._grid_host.minimumHeight() == 1120

    manager._update_dashboard_layout(600)
    assert manager.dashboard_layout_mode == "single"
    cards = (
        manager.video_card,
        manager.stats_card,
        manager.hardware_card,
        manager.chart_card,
        manager.log_card,
        manager.class_filter_card,
        manager.model_info_card,
    )
    assert [_grid_position(manager._grid, card) for card in cards] == [
        (row, 0, 1, 1) for row in range(len(cards))
    ]
    assert manager._grid_host.minimumHeight() == 1900


def test_inference_mode_reflows_and_restores_hidden_cards(qtbot):
    container = QWidget()
    qtbot.addWidget(container)
    manager = LayoutManager(container, config_manager=_Config())
    manager._update_dashboard_layout(1000, force=True)

    manager.set_inference_mode(True)
    manager._update_dashboard_layout(1000, force=True)

    assert manager.dashboard_layout_mode == "compact"
    assert _grid_position(manager._grid, manager.video_card) == (0, 0, 1, 2)
    assert _grid_position(manager._grid, manager.class_filter_card) == (2, 0, 1, 2)
    assert all(
        manager._grid.indexOf(card) == -1 and card.isHidden()
        for card in (manager.chart_card, manager.log_card, manager.model_info_card)
    )

    manager.set_inference_mode(False)
    manager._update_dashboard_layout(1000, force=True)

    assert _grid_position(manager._grid, manager.chart_card) == (2, 0, 1, 1)
    assert _grid_position(manager._grid, manager.log_card) == (2, 1, 1, 1)
    assert all(
        not card.isHidden()
        for card in (manager.chart_card, manager.log_card, manager.model_info_card)
    )


def test_real_scroll_viewport_has_no_horizontal_overflow_at_breakpoint(qtbot):
    container = QWidget()
    container.resize(1320, 800)
    qtbot.addWidget(container)
    manager = LayoutManager(container, config_manager=_Config())
    container.show()

    qtbot.waitUntil(lambda: manager._grid_scroll.viewport().width() >= 1280)
    manager._update_dashboard_layout(
        manager._grid_scroll.viewport().width(), force=True
    )
    qtbot.waitUntil(lambda: manager._grid_scroll.horizontalScrollBar().maximum() == 0)

    assert manager._grid_scroll.horizontalScrollBarPolicy() == (
        Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    )
    assert manager.dashboard_layout_mode == "wide"
    assert (
        manager._grid_host.minimumSizeHint().width()
        <= manager._grid_scroll.viewport().width()
    )
