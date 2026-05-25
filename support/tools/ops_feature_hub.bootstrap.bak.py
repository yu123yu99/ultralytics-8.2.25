#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Historical recovery bootstrap kept outside the runtime package tree."""

from __future__ import annotations

import importlib.util
import marshal
from pathlib import Path


def _load_last_known_good_bytecode() -> None:
    pyc_path = Path(importlib.util.cache_from_source(__file__))
    if not pyc_path.exists():
        raise ImportError(f"Missing compiled recovery module: {pyc_path}")
    with pyc_path.open("rb") as file_obj:
        file_obj.read(16)
        code = marshal.load(file_obj)
    if "_load_last_known_good_bytecode" in set(code.co_names):
        raise ImportError(
            "ops_feature_hub recovery bytecode was overwritten; restore "
            "yolov8/utils/ops_feature_hub.py "
            "from a backup or another worktree first."
        )
    exec(code, globals(), globals())


_load_last_known_good_bytecode()
