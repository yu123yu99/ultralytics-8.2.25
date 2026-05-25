#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lazy compatibility delegates for ops feature hub."""
from __future__ import annotations

from importlib import import_module

from yolov8.utils.ops_feature_hub_delegate_groups_core import DELEGATE_GROUPS as _CORE_DELEGATE_GROUPS
from yolov8.utils.ops_feature_hub_delegate_groups_governance import DELEGATE_GROUPS as _GOVERNANCE_DELEGATE_GROUPS
from yolov8.utils.ops_feature_hub_delegate_groups_multisite import DELEGATE_GROUPS as _MULTISITE_DELEGATE_GROUPS
from yolov8.utils.ops_feature_hub_delegate_groups_policy import DELEGATE_GROUPS as _POLICY_DELEGATE_GROUPS
from yolov8.utils.ops_feature_hub_delegate_groups_runtime import DELEGATE_GROUPS as _RUNTIME_DELEGATE_GROUPS


def _delegate(module_name: str, name: str):
    def _wrapped(*args, **kwargs):
        module = import_module(f"yolov8.utils.{module_name}")
        return getattr(module, name)(*args, **kwargs)

    _wrapped.__name__ = name
    return _wrapped


_DELEGATE_GROUPS: dict[str, tuple[str, ...]] = {}
for _group in (
    _CORE_DELEGATE_GROUPS,
    _POLICY_DELEGATE_GROUPS,
    _GOVERNANCE_DELEGATE_GROUPS,
    _MULTISITE_DELEGATE_GROUPS,
    _RUNTIME_DELEGATE_GROUPS,
):
    _DELEGATE_GROUPS.update(_group)

__all__ = [name for names in _DELEGATE_GROUPS.values() for name in names]

for _module_name, _names in _DELEGATE_GROUPS.items():
    for _name in _names:
        globals()[_name] = _delegate(_module_name, _name)

del _group, _module_name, _name, _names
