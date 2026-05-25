#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Composed state mixin for the model library page."""
from __future__ import annotations

from yolov8.gui.widgets.model_library_page_state_ab import ModelLibraryStateABMixin
from yolov8.gui.widgets.model_library_page_state_actions import ModelLibraryStateActionMixin
from yolov8.gui.widgets.model_library_page_state_core import ModelLibraryStateCoreMixin
from yolov8.gui.widgets.model_library_page_state_detail import ModelLibraryStateDetailMixin


class ModelLibraryStateMixin(
    ModelLibraryStateCoreMixin,
    ModelLibraryStateABMixin,
    ModelLibraryStateDetailMixin,
    ModelLibraryStateActionMixin,
):
    """Compose model-library state, table, detail, and readiness helpers."""


__all__ = ["ModelLibraryStateMixin"]
