from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _read_stylesheet(name: str) -> str:
    return (
        PROJECT_ROOT / "yolov8" / "gui" / "styles" / f"{name}.qss"
    ).read_text(encoding="utf-8")


def _section_between(text: str, start_marker: str, end_marker: str) -> str:
    start = text.index(start_marker)
    end = text.index(end_marker, start)
    return text[start:end]


def _block_for_selector(text: str, selector: str) -> str:
    start = text.index(selector)
    block_start = text.index("{", start)
    block_end = text.index("}", block_start)
    return text[start : block_end + 1]


def _blocks_for_selector(text: str, selector: str) -> list[str]:
    blocks = []
    start = 0
    while True:
        try:
            start = text.index(selector, start)
        except ValueError:
            return blocks
        block_start = text.index("{", start)
        block_end = text.index("}", block_start)
        blocks.append(text[start : block_end + 1])
        start = block_end + 1


def test_light_theme_tab_section_does_not_use_dark_surfaces():
    qss = _read_stylesheet("command_center_light")
    tab_section = _section_between(qss, "全局选项卡", "单选框")

    _assert_no_dark_surface_tokens(tab_section)


def test_light_theme_common_controls_do_not_use_dark_surfaces():
    qss = _read_stylesheet("command_center_light")
    selectors = (
        "QComboBox:hover",
        "QDialog",
        "QLineEdit:focus",
        "QSpinBox:focus, QDoubleSpinBox:focus",
        "QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus",
        "QTableWidget#DataTable",
        "QTableWidget#DataTable QHeaderView::section:hover",
        "QListView, QTreeView, QListWidget, QTreeWidget",
        "QScrollArea#ValidatePageScrollArea",
        "QPlainTextEdit#ReportPreviewEdit",
    )

    for selector in selectors:
        blocks = _blocks_for_selector(qss, selector)
        assert blocks
        for block in blocks:
            _assert_no_dark_surface_tokens(block)


def test_light_theme_app_chrome_does_not_use_dark_surfaces():
    qss = _read_stylesheet("command_center_light")
    selectors = (
        "QFrame#NavBar",
        "QFrame#ControlBar",
        "QFrame#StatusBar",
        "QScrollBar:vertical",
        "QScrollBar:horizontal",
        "QMenuBar",
    )

    for selector in selectors:
        blocks = _blocks_for_selector(qss, selector)
        assert blocks
        for block in blocks:
            _assert_no_dark_surface_tokens(block)


def _assert_no_dark_surface_tokens(section: str) -> None:
    dark_surface_tokens = (
        "rgba(17, 24, 39",
        "rgba(31, 41, 55",
        "#111827",
        "#0F172A",
        "#1F2937",
        "#1a2638",
    )

    for token in dark_surface_tokens:
        for line in section.splitlines():
            if "background" in line:
                assert token not in line
