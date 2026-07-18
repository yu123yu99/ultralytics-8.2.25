"""Theme tokens shared by plugin-market widgets."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from PySide6.QtGui import QColor

from yolov8.utils.common.env_config import get_config_manager


@dataclass(frozen=True)
class MarketTheme:
    name: str
    background: str
    card: str
    surface: str
    hover: str
    border: str
    accent: str
    primary_text: str
    muted_text: str
    dim_text: str
    success: str
    warning: str
    error: str
    managed: str
    subtle_opacity: float
    tint_opacity: float
    border_opacity: float
    selected_border_opacity: float
    hover_opacity: float

    def rgba(self, color: str, opacity: float) -> str:
        parsed = QColor(color)
        if not parsed.isValid():
            raise ValueError(f"Invalid plugin market color: {color!r}")
        normalized_opacity = min(1.0, max(0.0, float(opacity)))
        return (
            f"rgba({parsed.red()}, {parsed.green()}, {parsed.blue()}, "
            f"{normalized_opacity:.3f})"
        )


def get_market_theme(config: Any | None = None) -> MarketTheme:
    """Resolve plugin-market colors from the unified GUI configuration."""
    fallback_config = get_config_manager()
    source = config or fallback_config
    theme_name = str(source.get("gui.theme", fallback_config.get("gui.theme", None)) or "").lower()
    if theme_name not in {"dark", "light"}:
        raise ValueError(f"Unsupported plugin market theme: {theme_name!r}")

    prefix = f"gui.defaults.plugin_market.palette.{theme_name}"

    def required(name: str) -> str:
        key = f"{prefix}.{name}"
        value = source.get(key, None)
        if value in (None, ""):
            value = fallback_config.get(key, None)
        if value in (None, ""):
            raise KeyError(f"Missing plugin market theme config: {key}")
        return str(value)

    def required_float(name: str) -> float:
        return float(required(name))

    return MarketTheme(
        name=theme_name,
        background=required("background"),
        card=required("card"),
        surface=required("surface"),
        hover=required("hover"),
        border=required("border"),
        accent=required("accent"),
        primary_text=required("primary_text"),
        muted_text=required("muted_text"),
        dim_text=required("dim_text"),
        success=required("success"),
        warning=required("warning"),
        error=required("error"),
        managed=required("managed"),
        subtle_opacity=required_float("subtle_opacity"),
        tint_opacity=required_float("tint_opacity"),
        border_opacity=required_float("border_opacity"),
        selected_border_opacity=required_float("selected_border_opacity"),
        hover_opacity=required_float("hover_opacity"),
    )


__all__ = ["MarketTheme", "get_market_theme"]
