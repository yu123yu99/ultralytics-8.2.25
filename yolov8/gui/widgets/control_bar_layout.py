"""Configuration-backed responsive metrics for the main control bar."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal


ControlBarMode = Literal["wide", "compact", "narrow"]


def _required_positive_int(config: Any, key: str) -> int:
    value = config.get(key, None)
    if isinstance(value, bool):
        raise ValueError(f"Control-bar layout config must be a positive integer: {key}")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Control-bar layout config is missing or invalid: {key}") from exc
    if parsed <= 0:
        raise ValueError(f"Control-bar layout config must be greater than zero: {key}")
    return parsed


@dataclass(frozen=True)
class ControlBarModeMetrics:
    """Width and spacing metrics for one responsive mode."""

    spacing_px: int
    margin_px: int
    model_width_px: int
    source_width_px: int
    conf_label_width_px: int
    slider_width_px: int
    refresh_button_width_px: int
    open_button_width_px: int
    record_button_width_px: int
    start_button_width_px: int


@dataclass(frozen=True)
class ControlBarLayoutSettings:
    """Responsive breakpoints and per-mode metrics loaded from unified config."""

    wide_breakpoint_px: int
    narrow_breakpoint_px: int
    wide: ControlBarModeMetrics
    compact: ControlBarModeMetrics
    narrow: ControlBarModeMetrics

    @classmethod
    def from_config(cls, config: Any) -> "ControlBarLayoutSettings":
        prefix = "gui.defaults.control_bar"

        def load_mode(mode: ControlBarMode) -> ControlBarModeMetrics:
            mode_prefix = f"{prefix}.{mode}"
            return ControlBarModeMetrics(
                **{
                    field_name: _required_positive_int(config, f"{mode_prefix}.{field_name}")
                    for field_name in ControlBarModeMetrics.__dataclass_fields__
                }
            )

        settings = cls(
            wide_breakpoint_px=_required_positive_int(config, f"{prefix}.wide_breakpoint_px"),
            narrow_breakpoint_px=_required_positive_int(config, f"{prefix}.narrow_breakpoint_px"),
            wide=load_mode("wide"),
            compact=load_mode("compact"),
            narrow=load_mode("narrow"),
        )
        if settings.narrow_breakpoint_px >= settings.wide_breakpoint_px:
            raise ValueError("Control-bar narrow breakpoint must be lower than the wide breakpoint")
        return settings

    def mode(self, width: int) -> ControlBarMode:
        if width >= self.wide_breakpoint_px:
            return "wide"
        if width >= self.narrow_breakpoint_px:
            return "compact"
        return "narrow"

    def metrics(self, mode: ControlBarMode) -> ControlBarModeMetrics:
        return getattr(self, mode)


__all__ = ["ControlBarLayoutSettings", "ControlBarMode", "ControlBarModeMetrics"]
