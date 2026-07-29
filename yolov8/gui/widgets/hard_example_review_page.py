#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Hard example review page facade."""
# Split modules resolve injected dependencies through this host module.
# ruff: noqa: F401
from __future__ import annotations

import logging
from typing import List, Optional

from PySide6.QtCore import QThread
from PySide6.QtWidgets import QApplication, QMessageBox, QWidget

from yolov8.gui.widgets.hard_example_review_helpers import (
    _AnnotatedImageView,
    _CommitWorker,
    _ScanWorker,
    _WeatherAugWorker,
)
from yolov8.gui.widgets.hard_example_review_page_active import (
    install_hard_example_review_page_active,
)
from yolov8.gui.widgets.hard_example_review_page_lifecycle import (
    install_hard_example_review_page_lifecycle,
)
from yolov8.gui.widgets.hard_example_review_page_review_actions import (
    install_hard_example_review_page_review_actions,
)
from yolov8.gui.widgets.hard_example_review_page_sections import (
    install_hard_example_review_page_sections,
)
from yolov8.gui.widgets.hard_example_review_page_weather import (
    install_hard_example_review_page_weather,
)
from yolov8.utils.ops_feature_hub import (
    ACTIVE_LEARNING_STATUS_ACCEPTED,
    ACTIVE_LEARNING_STATUS_PENDING,
    ACTIVE_LEARNING_STATUS_REJECTED,
    ACTIVE_LEARNING_STATUS_TRAINING,
    export_active_learning_manifest,
    list_active_learning_samples,
    summarize_active_learning_status,
    update_active_learning_sample_status,
)

logger = logging.getLogger(__name__)


class HardExampleReviewPage(QWidget):
    """Main widget for the hard example review workflow."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._reviewer = None
        self._samples = []
        self._visible_indices: List[int] = []
        self._cur_idx = 0
        self._scan_dir = None
        self._output_dir = None
        self._active_pool_mode = False
        self._active_pool_records = []
        self._active_pool_by_image = {}
        self._scan_thread = None
        self._commit_thread = None
        self._weather_thread: Optional[QThread] = None
        self._weather_worker: Optional[_WeatherAugWorker] = None
        self._setup_ui()
        self._refresh_selection_summary()
        self._setup_shortcuts()

        app = QApplication.instance()
        if app:
            app.aboutToQuit.connect(self._cleanup_threads_on_exit)


install_hard_example_review_page_lifecycle(HardExampleReviewPage)
install_hard_example_review_page_active(HardExampleReviewPage)
install_hard_example_review_page_review_actions(HardExampleReviewPage)
install_hard_example_review_page_weather(HardExampleReviewPage)
install_hard_example_review_page_sections(HardExampleReviewPage)


__all__ = ["HardExampleReviewPage"]
