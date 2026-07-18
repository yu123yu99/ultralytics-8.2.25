#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pure-Paddle fallback for PaddleDetection deformable attention."""
from __future__ import annotations

import importlib.util
from pathlib import Path

try:
    from _runtime_bootstrap import prime_torch_runtime
except ImportError:
    from yolov8.utils.common.runtime_bootstrap import prime_torch_runtime

prime_torch_runtime()

def _load_binary_module():
    module_path = (
        Path(__file__).resolve().parent
        / "ppdet"
        / "modeling"
        / "transformers"
        / "ext_op"
        / "deformable_detr_ops.pyd"
    )
    if not module_path.exists():
        return None
    spec = importlib.util.spec_from_file_location("_ppyoloe_deformable_detr_ops_binary", module_path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_BINARY_MODULE = _load_binary_module()
if _BINARY_MODULE is not None:
    ms_deformable_attn = _BINARY_MODULE.ms_deformable_attn
else:
    def ms_deformable_attn(*args, **kwargs):
        from ppdet.modeling.transformers.utils import deformable_attention_core_func

        return deformable_attention_core_func(*args, **kwargs)


__all__ = ["ms_deformable_attn"]
