#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Helper classes extracted from TrainPage."""

from __future__ import annotations

from yolov8.gui.widgets import train_page_helpers_common as _common
from yolov8.gui.widgets.train_page_helpers_common import _normalize_training_cache
from yolov8.gui.widgets.train_page_helpers_augmentation import _AugParamPanel
from yolov8.gui.widgets.train_page_helpers_sections import _CollapsibleSection
from yolov8.gui.widgets.train_page_helpers_stdout import _StdoutCapture
from yolov8.gui.widgets.train_page_helpers_worker import _TrainWorker

for _helper_cls in (_AugParamPanel, _CollapsibleSection, _StdoutCapture, _TrainWorker):
    _helper_cls.__module__ = __name__


def __getattr__(name: str):
    """Preserve injectable helper attributes without wildcard imports."""

    if name in _common.__all__:
        return getattr(_common, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_common.__all__))


__all__ = [
    "_AugParamPanel",
    "_CollapsibleSection",
    "_StdoutCapture",
    "_TrainWorker",
    "_normalize_training_cache",
]
