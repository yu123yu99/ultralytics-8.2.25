#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared helpers for the multi-site batch tasks page."""
from __future__ import annotations

from importlib import import_module
from typing import Any

_PAGE_MODULE = "yolov8.gui.widgets.multi_site_batch_tasks_page"


def page_attr(name: str) -> Any:
    """Resolve attributes from the facade module so tests can monkeypatch them."""
    return getattr(import_module(_PAGE_MODULE), name)
