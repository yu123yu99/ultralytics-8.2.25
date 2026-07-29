#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Font helpers for the Qt GUI."""

from __future__ import annotations

import os
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import QApplication


UI_FONT_FALLBACKS: tuple[str, ...] = (
    "Microsoft YaHei UI",
    "Microsoft YaHei",
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "SimHei",
    "PingFang SC",
    "WenQuanYi Micro Hei",
    "Segoe UI",
    "Arial",
)

MONO_FONT_FALLBACKS: tuple[str, ...] = (
    "Cascadia Code",
    "Consolas",
    "JetBrains Mono",
    "Courier New",
    "Microsoft YaHei UI",
    "Microsoft YaHei",
)

CJK_FONT_FILE_NAMES: tuple[str, ...] = (
    "msyh.ttc",
    "msyh.ttf",
    "msyhbd.ttc",
    "simhei.ttf",
    "simsun.ttc",
    "NotoSansCJK-Regular.ttc",
    "NotoSansCJKsc-Regular.otf",
    "SourceHanSansSC-Regular.otf",
    "PingFang.ttc",
)

APPLICATION_FONTS_CONFIGURED_PROPERTY = "yolov8_fonts_configured"


def _available_font_map(available_families: Iterable[str] | None = None) -> dict[str, str]:
    families = list(available_families) if available_families is not None else QFontDatabase.families()
    return {family.casefold(): family for family in families}


def _font_search_dirs() -> list[Path]:
    dirs: list[Path] = []

    env_font_file = os.getenv("YOLOV8_GUI_FONT_FILE")
    if env_font_file:
        dirs.append(Path(env_font_file).expanduser().parent)

    env_font_dir = os.getenv("YOLOV8_GUI_FONT_DIR")
    if env_font_dir:
        dirs.append(Path(env_font_dir).expanduser())

    if sys.platform.startswith("win"):
        windows_dir = Path(os.getenv("WINDIR", r"C:\Windows"))
        dirs.append(windows_dir / "Fonts")
    elif sys.platform == "darwin":
        dirs.extend([Path("/System/Library/Fonts"), Path("/Library/Fonts")])
    else:
        dirs.extend(
            [
                Path("/usr/share/fonts/opentype/noto"),
                Path("/usr/share/fonts/truetype/noto"),
                Path("/usr/share/fonts/opentype/source-han-sans"),
                Path("/usr/share/fonts/truetype/wqy"),
                Path("/usr/local/share/fonts"),
            ]
        )

    seen: set[Path] = set()
    unique_dirs: list[Path] = []
    for directory in dirs:
        resolved = directory.resolve() if directory.exists() else directory
        if resolved not in seen:
            unique_dirs.append(directory)
            seen.add(resolved)
    return unique_dirs


def iter_font_file_candidates(extra_paths: Iterable[str | Path] | None = None) -> list[Path]:
    candidates: list[Path] = []

    env_font_file = os.getenv("YOLOV8_GUI_FONT_FILE")
    if env_font_file:
        candidates.append(Path(env_font_file).expanduser())

    if extra_paths:
        candidates.extend(Path(path).expanduser() for path in extra_paths)

    for directory in _font_search_dirs():
        for file_name in CJK_FONT_FILE_NAMES:
            candidates.append(directory / file_name)

    seen: set[Path] = set()
    unique_candidates: list[Path] = []
    for candidate in candidates:
        key = candidate.resolve() if candidate.exists() else candidate
        if key not in seen:
            unique_candidates.append(candidate)
            seen.add(key)
    return unique_candidates


def load_application_font_files(extra_paths: Iterable[str | Path] | None = None) -> list[str]:
    loaded_families: list[str] = []
    seen: set[str] = set()

    for font_path in iter_font_file_candidates(extra_paths):
        if not font_path.exists() or not font_path.is_file():
            continue
        font_id = QFontDatabase.addApplicationFont(str(font_path))
        if font_id < 0:
            continue
        for family in QFontDatabase.applicationFontFamilies(font_id):
            if family.casefold() not in seen:
                loaded_families.append(family)
                seen.add(family.casefold())

    return loaded_families


def select_font_family(
    candidates: Sequence[str] = UI_FONT_FALLBACKS,
    available_families: Iterable[str] | None = None,
    default_family: str | None = None,
) -> str:
    available = _available_font_map(available_families)

    if not available:
        return candidates[0] if candidates else (default_family or "")

    for family in candidates:
        installed_family = available.get(family.casefold())
        if installed_family:
            return installed_family

    return default_family or next(iter(available.values()))


def font_family_stack(candidates: Sequence[str] = UI_FONT_FALLBACKS) -> str:
    quoted = [f'"{family}"' for family in candidates]
    return ", ".join(quoted + ["sans-serif"])


def configure_font_substitutions() -> None:
    ui_fallbacks = list(UI_FONT_FALLBACKS)
    mono_fallbacks = list(MONO_FONT_FALLBACKS)

    for family in ("Segoe UI", "Arial", "Helvetica", "Sans Serif", "sans-serif", "MS Shell Dlg 2"):
        QFont.insertSubstitutions(family, ui_fallbacks)

    for family in ("Fixedsys", "monospace", "Monospace", "Courier", "Courier New"):
        QFont.insertSubstitutions(family, mono_fallbacks)


def make_ui_font(point_size: int = 10, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    return QFont(select_font_family(UI_FONT_FALLBACKS), point_size, weight)


def make_mono_font(point_size: int = 10, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    return QFont(select_font_family(MONO_FONT_FALLBACKS), point_size, weight)


def configure_application_fonts(
    app: QApplication,
    point_size: int = 10,
    available_families: Iterable[str] | None = None,
) -> QFont:
    configure_font_substitutions()
    loaded_families = load_application_font_files()
    detected_families = list(available_families) if available_families is not None else QFontDatabase.families()
    font_families = [*detected_families, *loaded_families]
    family = select_font_family(
        UI_FONT_FALLBACKS,
        available_families=font_families,
        default_family=app.font().family(),
    )
    font = QFont(family, point_size)
    font.setHintingPreference(QFont.HintingPreference.PreferDefaultHinting)
    app.setFont(font)
    return font


def ensure_application_fonts(app: QApplication | None = None, point_size: int = 10) -> QFont | None:
    target_app = app or QApplication.instance()
    configure_font_substitutions()
    if target_app is None:
        return None
    if target_app.property(APPLICATION_FONTS_CONFIGURED_PROPERTY):
        return target_app.font()

    font = configure_application_fonts(target_app, point_size=point_size)
    target_app.setProperty(APPLICATION_FONTS_CONFIGURED_PROPERTY, True)
    return font


__all__ = [
    "APPLICATION_FONTS_CONFIGURED_PROPERTY",
    "UI_FONT_FALLBACKS",
    "MONO_FONT_FALLBACKS",
    "configure_application_fonts",
    "configure_font_substitutions",
    "ensure_application_fonts",
    "font_family_stack",
    "iter_font_file_candidates",
    "load_application_font_files",
    "make_mono_font",
    "make_ui_font",
    "select_font_family",
]
