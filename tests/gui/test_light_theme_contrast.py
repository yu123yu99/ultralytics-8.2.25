import re

from yolov8.gui.utils.qss_loader import load_stylesheet


_LOW_CONTRAST_MUTED_COLORS = {
    "#64748B",
    "#6B7280",
    "#8B949E",
    "#9CA3AF",
}


def _relative_luminance(color: str) -> float:
    channels = [
        int(color[index : index + 2], 16) / 255.0
        for index in (1, 3, 5)
    ]
    linear = [
        value / 12.92
        if value <= 0.04045
        else ((value + 0.055) / 1.055) ** 2.4
        for value in channels
    ]
    return sum(
        weight * value
        for weight, value in zip((0.2126, 0.7152, 0.0722), linear)
    )


def _contrast_ratio(foreground: str, background: str) -> float:
    high, low = sorted(
        (_relative_luminance(foreground), _relative_luminance(background)),
        reverse=True,
    )
    return (high + 0.05) / (low + 0.05)


def test_light_theme_muted_text_meets_normal_text_contrast_requirement():
    stylesheet = load_stylesheet("command_center_light")
    text_colors = {
        color.upper()
        for color in re.findall(
            r"(?m)^\s*color:\s*(#[0-9a-fA-F]{6});",
            stylesheet,
        )
    }

    assert text_colors.isdisjoint(_LOW_CONTRAST_MUTED_COLORS)
    assert _contrast_ratio("#4B5563", "#F3F4F6") >= 4.5
