#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared geometry helpers for compact GUI controls."""

from __future__ import annotations

from PySide6.QtWidgets import QPushButton


ACTION_BUTTON_MIN_HEIGHT = 32


def apply_action_button_metrics(
    button: QPushButton,
    *,
    min_width: int | None = None,
    fixed_width: int | None = None,
) -> QPushButton:
    """Apply the shared readable button height and optional width constraints."""
    button.setMinimumHeight(ACTION_BUTTON_MIN_HEIGHT)
    if fixed_width is not None:
        button.setFixedWidth(fixed_width)
    elif min_width is not None:
        button.setMinimumWidth(min_width)
    return button


__all__ = ["ACTION_BUTTON_MIN_HEIGHT", "apply_action_button_metrics"]
