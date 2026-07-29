#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compatibility facade for shared ops feature hub helpers."""
from __future__ import annotations

from yolov8.utils.ops_feature_hub_compat_common import *  # noqa: F403
from yolov8.utils.ops_feature_hub_compat_common import __all__ as _COMMON_EXPORTS
from yolov8.utils.ops_feature_hub_compat_paths import *  # noqa: F403
from yolov8.utils.ops_feature_hub_compat_paths import __all__ as _PATH_EXPORTS
from yolov8.utils.ops_feature_hub_compat_state import *  # noqa: F403
from yolov8.utils.ops_feature_hub_compat_state import __all__ as _STATE_EXPORTS
from yolov8.utils.ops_feature_hub_constants import *  # noqa: F403
from yolov8.utils.ops_gui_localization_terms import (
    _GUI_ALLOWED_TECH_TERMS as _GUI_ALLOWED_TECH_TERMS,
    _GUI_ENGLISH_RE as _GUI_ENGLISH_RE,
    _GUI_FIX_PHRASES as _GUI_FIX_PHRASES,
    _GUI_FIX_WORDS as _GUI_FIX_WORDS,
    _GUI_STYLE_MARKERS as _GUI_STYLE_MARKERS,
)
from yolov8.utils.ops_report_writers import *  # noqa: F403
from yolov8.utils.ops_report_writers import __all__ as _REPORT_EXPORTS

_GUI_TERM_EXPORTS = [
    "_GUI_ALLOWED_TECH_TERMS",
    "_GUI_ENGLISH_RE",
    "_GUI_FIX_PHRASES",
    "_GUI_FIX_WORDS",
    "_GUI_STYLE_MARKERS",
]

__all__ = [  # noqa: PLE0604 - validated composition of string-only export lists
    *_COMMON_EXPORTS,
    *_REPORT_EXPORTS,
    *_PATH_EXPORTS,
    *_STATE_EXPORTS,
    *_GUI_TERM_EXPORTS,
]

del _COMMON_EXPORTS
del _REPORT_EXPORTS
del _PATH_EXPORTS
del _STATE_EXPORTS
del _GUI_TERM_EXPORTS
