#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local REST API package."""

from importlib import import_module
from types import ModuleType


def __getattr__(name: str) -> ModuleType:
    if name == "server":
        module = import_module(f"{__name__}.server")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["server"]
