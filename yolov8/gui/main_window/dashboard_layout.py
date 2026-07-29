"""Validated responsive layout settings for the command-center dashboard."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal


DashboardLayoutMode = Literal["wide", "compact", "single"]


def _required_positive_int(config: Any, key: str) -> int:
    value = config.get(key, None)
    if isinstance(value, bool):
        raise ValueError(f"仪表盘布局配置必须为正整数: {key}")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"仪表盘布局配置缺失或无效: {key}") from exc
    if parsed <= 0:
        raise ValueError(f"仪表盘布局配置必须大于 0: {key}")
    return parsed


@dataclass(frozen=True)
class DashboardLayoutSettings:
    """Responsive breakpoints and scroll-host heights loaded from config."""

    wide_breakpoint_px: int
    compact_breakpoint_px: int
    quick_actions_three_column_breakpoint_px: int
    quick_actions_two_column_breakpoint_px: int
    video_card_min_width_px: int
    video_card_min_height_px: int
    grid_height_wide_px: int
    grid_height_compact_px: int
    grid_height_single_px: int

    @classmethod
    def from_config(cls, config: Any) -> "DashboardLayoutSettings":
        prefix = "gui.defaults.dashboard"
        settings = cls(
            wide_breakpoint_px=_required_positive_int(
                config, f"{prefix}.wide_breakpoint_px"
            ),
            compact_breakpoint_px=_required_positive_int(
                config, f"{prefix}.compact_breakpoint_px"
            ),
            quick_actions_three_column_breakpoint_px=_required_positive_int(
                config,
                f"{prefix}.quick_actions_three_column_breakpoint_px",
            ),
            quick_actions_two_column_breakpoint_px=_required_positive_int(
                config,
                f"{prefix}.quick_actions_two_column_breakpoint_px",
            ),
            video_card_min_width_px=_required_positive_int(
                config, f"{prefix}.video_card_min_width_px"
            ),
            video_card_min_height_px=_required_positive_int(
                config, f"{prefix}.video_card_min_height_px"
            ),
            grid_height_wide_px=_required_positive_int(
                config, f"{prefix}.grid_height_wide_px"
            ),
            grid_height_compact_px=_required_positive_int(
                config, f"{prefix}.grid_height_compact_px"
            ),
            grid_height_single_px=_required_positive_int(
                config, f"{prefix}.grid_height_single_px"
            ),
        )
        if settings.compact_breakpoint_px >= settings.wide_breakpoint_px:
            raise ValueError("仪表盘 compact_breakpoint_px 必须小于 wide_breakpoint_px")
        if (
            settings.quick_actions_two_column_breakpoint_px
            >= settings.quick_actions_three_column_breakpoint_px
        ):
            raise ValueError("快速入口两列断点必须小于三列断点")
        if not (
            settings.grid_height_wide_px
            < settings.grid_height_compact_px
            < settings.grid_height_single_px
        ):
            raise ValueError("仪表盘网格高度必须按 wide、compact、single 严格递增")
        return settings

    def dashboard_mode(self, width: int) -> DashboardLayoutMode:
        if width >= self.wide_breakpoint_px:
            return "wide"
        if width >= self.compact_breakpoint_px:
            return "compact"
        return "single"

    def quick_action_columns(self, width: int) -> int:
        if width >= self.quick_actions_three_column_breakpoint_px:
            return 3
        if width >= self.quick_actions_two_column_breakpoint_px:
            return 2
        return 1


__all__ = ["DashboardLayoutMode", "DashboardLayoutSettings"]
