#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared helpers for the model release linkage page modules."""

from __future__ import annotations

import sys

_PAGE_MODULE = "yolov8.gui.widgets.model_release_linkage_page"


def page_attr(name: str):
    module = sys.modules.get(_PAGE_MODULE)
    if module is None or not hasattr(module, name):
        raise AttributeError(f"{_PAGE_MODULE} has no attribute {name!r}")
    return getattr(module, name)
