#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compatibility facade for DatasetPage augmentation tabs."""

# Split implementations resolve these facade attributes at runtime so tests and
# integrations can replace them without importing the implementation modules.
# ruff: noqa: F401

from __future__ import annotations

from yolov8.gui.widgets.dataset_page_augment_presets import (
    _apply_augmentation_preset as _apply_augmentation_preset_impl,
    _compare_augmentation_preset as _compare_augmentation_preset_impl,
    _current_augmentation_preset_payload as _current_augmentation_preset_payload_impl,
    _refresh_augmentation_presets as _refresh_augmentation_presets_impl,
    _save_augmentation_preset as _save_augmentation_preset_impl,
    _set_augmentation_controls_from_payload as _set_augmentation_controls_from_payload_impl,
)
from yolov8.gui.widgets.dataset_page_augment_run import (
    _on_augment_cancel as _on_augment_cancel_impl,
    _on_augment_run as _on_augment_run_impl,
)
from yolov8.gui.widgets.dataset_page_augment_sections import (
    _augment_task_type_items,
    _build_augment_tab as _build_augment_tab_impl,
)
from yolov8.gui.widgets.dataset_page_augment_worker import (
    _AugmentThread,
    _flip_labels,
    _make_mosaic,
    _rotate_img_labels,
)
from yolov8.gui.widgets.gui_defaults import get_gui_int_default
from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.utils.ops_feature_hub import (
    compare_dataset_augmentation_preset,
    list_dataset_augmentation_presets,
    save_dataset_augmentation_preset,
)


def _dataset_augment_default_int(key: str) -> int:
    return get_gui_int_default(f"dataset_page_augment.{key}")


def _dataset_augment_preview(text: object, max_chars_key: str) -> str:
    value = str(text)
    max_chars = max(1, _dataset_augment_default_int(max_chars_key))
    if len(value) <= max_chars:
        return value
    return f"{value[:max_chars]}..."


def _dataset_augment_duration_name(level: str) -> str:
    return {
        "OK": "success",
        "ERROR": "error",
        "WARN": "warning",
        "INFO": "info",
    }.get(str(level).upper(), "info")


def _show_dataset_augment_toast(
    message: str, level: str, duration_name: str | None = None
) -> None:
    ToastNotification.show_message(
        message,
        level=level,
        duration_ms=_dataset_augment_default_int(
            f"toast_{duration_name or _dataset_augment_duration_name(level)}_duration_ms"
        ),
    )


def _build_augment_tab(self):
    return _build_augment_tab_impl(self)


def _current_augmentation_preset_payload(self) -> dict:
    return _current_augmentation_preset_payload_impl(self)


def _set_augmentation_controls_from_payload(self, payload: dict) -> None:
    return _set_augmentation_controls_from_payload_impl(self, payload)


def _refresh_augmentation_presets(self, selected_preset_id: str = "") -> None:
    return _refresh_augmentation_presets_impl(self, selected_preset_id)


def _save_augmentation_preset(self) -> None:
    return _save_augmentation_preset_impl(self)


def _apply_augmentation_preset(self) -> None:
    return _apply_augmentation_preset_impl(self)


def _compare_augmentation_preset(self) -> None:
    return _compare_augmentation_preset_impl(self)


def _on_augment_run(self) -> None:
    return _on_augment_run_impl(self)


def _on_augment_cancel(self) -> None:
    return _on_augment_cancel_impl(self)


def install_dataset_page_augment_tab(dataset_page_cls) -> None:
    """Attach augment tab methods to DatasetPage."""
    for fn in [
        _build_augment_tab,
        _current_augmentation_preset_payload,
        _set_augmentation_controls_from_payload,
        _refresh_augmentation_presets,
        _save_augmentation_preset,
        _apply_augmentation_preset,
        _compare_augmentation_preset,
        _on_augment_run,
        _on_augment_cancel,
    ]:
        setattr(dataset_page_cls, fn.__name__, fn)


__all__ = [
    "install_dataset_page_augment_tab",
]
