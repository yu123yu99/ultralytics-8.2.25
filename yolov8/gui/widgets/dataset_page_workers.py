#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reusable worker threads extracted from DatasetPage."""

from __future__ import annotations

from yolov8.gui.widgets.dataset_page_workers_core import (
    _RemapThread,
    _QualityThread,
    _AugThread,
    _ConvertThread,
    _AutoLabelThread,
    _AnalysisThread,
)
from yolov8.gui.widgets.dataset_page_workers_split import (
    _DedupRemovalThread,
    _DedupRestoreThread,
    _DeduplicationThread,
    _SplitMergeThread,
)
from yolov8.gui.widgets.dataset_page_workers_synthesis import (
    _ClusterThread,
    _PoissonThread,
    _BlendThread,
)


for _worker_cls in (
    _RemapThread,
    _QualityThread,
    _AugThread,
    _ConvertThread,
    _AutoLabelThread,
    _AnalysisThread,
    _SplitMergeThread,
    _DeduplicationThread,
    _DedupRemovalThread,
    _DedupRestoreThread,
    _ClusterThread,
    _PoissonThread,
    _BlendThread,
):
    _worker_cls.__module__ = __name__

__all__ = [
    '_AnalysisThread',
    '_AugThread',
    '_AutoLabelThread',
    '_BlendThread',
    '_ClusterThread',
    '_ConvertThread',
    '_DedupRemovalThread',
    '_DedupRestoreThread',
    '_DeduplicationThread',
    '_PoissonThread',
    '_QualityThread',
    '_RemapThread',
    '_SplitMergeThread',
]
