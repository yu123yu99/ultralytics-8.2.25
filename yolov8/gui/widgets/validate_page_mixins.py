#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Composed behavior mixin for ValidatePage."""
from __future__ import annotations

from yolov8.gui.widgets.validate_page_export import ValidatePageExportMixin
from yolov8.gui.widgets.validate_page_lifecycle import ValidatePageLifecycleMixin
from yolov8.gui.widgets.validate_page_reports import ValidatePageReportsMixin
from yolov8.gui.widgets.validate_page_run import ValidatePageRunMixin
from yolov8.gui.widgets.validate_page_state import ValidatePageStateMixin


class ValidatePageBehaviorMixin(
    ValidatePageLifecycleMixin,
    ValidatePageStateMixin,
    ValidatePageRunMixin,
    ValidatePageExportMixin,
    ValidatePageReportsMixin,
):
    """Compose ValidatePage selection, run, export, and report-center behavior."""


__all__ = ["ValidatePageBehaviorMixin"]
