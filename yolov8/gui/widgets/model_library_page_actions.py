"""Action mixin aggregator for the model library page."""

from __future__ import annotations

from yolov8.gui.widgets.model_library_page_ab_actions import ModelLibraryABActionMixin
from yolov8.gui.widgets.model_library_page_import_actions import ModelLibraryImportActionMixin
from yolov8.gui.widgets.model_library_page_release_actions import ModelLibraryReleaseActionMixin


class ModelLibraryActionMixin(
    ModelLibraryImportActionMixin,
    ModelLibraryABActionMixin,
    ModelLibraryReleaseActionMixin,
):
    """Compose model-library action groups without exposing multiple bases to the page."""


__all__ = ["ModelLibraryActionMixin"]
