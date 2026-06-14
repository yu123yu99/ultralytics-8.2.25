#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared process-local worker for native model inference calls."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="YoloInferenceWorker")


def run_on_inference_worker(func: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
    return _EXECUTOR.submit(func, *args, **kwargs).result()
