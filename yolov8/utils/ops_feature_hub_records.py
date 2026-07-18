#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compatibility exports for ops feature hub dataclass records."""
from __future__ import annotations

from yolov8.utils.ops_feature_hub_records_core import *  # noqa: F403
from yolov8.utils.ops_feature_hub_records_core import __all__ as _ops_feature_hub_records_core_all
from yolov8.utils.ops_feature_hub_records_multisite import *  # noqa: F403
from yolov8.utils.ops_feature_hub_records_multisite import __all__ as _ops_feature_hub_records_multisite_all
from yolov8.utils.ops_feature_hub_records_runtime import *  # noqa: F403
from yolov8.utils.ops_feature_hub_records_runtime import __all__ as _ops_feature_hub_records_runtime_all
from yolov8.utils.ops_feature_hub_records_governance import *  # noqa: F403
from yolov8.utils.ops_feature_hub_records_governance import __all__ as _ops_feature_hub_records_governance_all
from yolov8.utils.ops_feature_hub_records_policy import *  # noqa: F403
from yolov8.utils.ops_feature_hub_records_policy import __all__ as _ops_feature_hub_records_policy_all

__all__ = [  # noqa: PLE0604 - validated composition of string-only export lists
    *_ops_feature_hub_records_core_all,
    *_ops_feature_hub_records_multisite_all,
    *_ops_feature_hub_records_runtime_all,
    *_ops_feature_hub_records_governance_all,
    *_ops_feature_hub_records_policy_all,
]

for _name in __all__:
    _record = globals().get(_name)
    if _record is not None and hasattr(_record, "__module__"):
        _record.__module__ = __name__

del _name, _record
del _ops_feature_hub_records_core_all
del _ops_feature_hub_records_multisite_all
del _ops_feature_hub_records_runtime_all
del _ops_feature_hub_records_governance_all
del _ops_feature_hub_records_policy_all
