from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QFont

from yolov8.gui.utils import font_manager
from yolov8.gui.utils.font_manager import (
    UI_FONT_FALLBACKS,
    APPLICATION_FONTS_CONFIGURED_PROPERTY,
    configure_application_fonts,
    ensure_application_fonts,
    font_family_stack,
    iter_font_file_candidates,
    select_font_family,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_select_font_family_prefers_available_chinese_font():
    family = select_font_family(
        ("Missing Font", "Microsoft YaHei UI", "Segoe UI"),
        available_families=("Arial", "Microsoft YaHei UI"),
        default_family="Arial",
    )

    assert family == "Microsoft YaHei UI"


def test_select_font_family_uses_first_candidate_when_font_database_is_empty():
    family = select_font_family(
        ("Microsoft YaHei UI", "Segoe UI"),
        available_families=(),
        default_family="Arial",
    )

    assert family == "Microsoft YaHei UI"


def test_configure_application_fonts_sets_preferred_family_with_empty_database(qapp, monkeypatch, request):
    previous_font = QFont(qapp.font())
    request.addfinalizer(lambda: qapp.setFont(previous_font))
    monkeypatch.setattr(
        "yolov8.gui.utils.font_manager.load_application_font_files",
        lambda: [],
    )
    font = configure_application_fonts(qapp, available_families=())

    assert font.family() == UI_FONT_FALLBACKS[0]
    assert qapp.font().family() == UI_FONT_FALLBACKS[0]


def test_ensure_application_fonts_configures_qapp_once(qapp, monkeypatch, request):
    previous_font = QFont(qapp.font())
    previous_property = qapp.property(APPLICATION_FONTS_CONFIGURED_PROPERTY)

    def restore_application_font_state():
        qapp.setFont(previous_font)
        qapp.setProperty(APPLICATION_FONTS_CONFIGURED_PROPERTY, previous_property)

    request.addfinalizer(restore_application_font_state)
    qapp.setProperty(APPLICATION_FONTS_CONFIGURED_PROPERTY, False)
    calls = []

    def fake_configure_application_fonts(app, point_size=10, available_families=None):
        calls.append((app, point_size, available_families))
        font = QFont("Microsoft YaHei UI", point_size)
        app.setFont(font)
        return font

    monkeypatch.setattr(font_manager, "configure_application_fonts", fake_configure_application_fonts)

    first_font = ensure_application_fonts(qapp, point_size=11)
    second_font = ensure_application_fonts(qapp, point_size=12)

    assert calls == [(qapp, 11, None)]
    assert qapp.property(APPLICATION_FONTS_CONFIGURED_PROPERTY) is True
    assert first_font.family() == "Microsoft YaHei UI"
    assert second_font.family() == "Microsoft YaHei UI"


def test_command_center_qss_uses_chinese_font_stack_first():
    qss = (PROJECT_ROOT / "yolov8" / "gui" / "styles" / "command_center.qss").read_text(encoding="utf-8")

    assert '"Microsoft YaHei UI"' in qss
    assert qss.index('"Microsoft YaHei UI"') < qss.index('"Segoe UI"')
    assert '"SimHei"' in qss


def test_font_family_stack_keeps_sans_serif_fallback():
    stack = font_family_stack(("Microsoft YaHei UI", "Segoe UI"))

    assert stack == '"Microsoft YaHei UI", "Segoe UI", sans-serif'


def test_font_file_candidates_include_configured_font_file(monkeypatch, tmp_path):
    font_file = tmp_path / "custom-cjk.ttf"
    monkeypatch.setenv("YOLOV8_GUI_FONT_FILE", str(font_file))

    assert iter_font_file_candidates()[0] == font_file
