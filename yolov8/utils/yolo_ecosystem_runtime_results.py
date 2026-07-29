#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Result data structures for external YOLO ecosystem runtimes."""
from __future__ import annotations

from dataclasses import dataclass, field

@dataclass(slots=True)
class EcosystemRuntimeInfo:
    family: str
    display_name: str
    root_dir: str = ""
    train_entry: str = ""
    val_entry: str = ""
    export_python: str = ""
    python_executable: str = ""
    available: bool = False
    missing_reason: str = ""
    discovery_notes: list[str] = field(default_factory=list)

    @property
    def can_train(self) -> bool:
        return self.available and bool(self.train_entry)

    @property
    def can_val(self) -> bool:
        return self.available and bool(self.val_entry)

    def describe(self) -> str:
        if self.available:
            return f"{self.display_name} runtime：{self.root_dir or 'python-package'}"
        return self.missing_reason or f"未找到 {self.display_name} runtime"


@dataclass(slots=True)
class EcosystemRuntimeInstallResult:
    family: str
    display_name: str
    success: bool
    root_dir: str
    repo_url: str
    message: str
    command_log: list[str] = field(default_factory=list)
    runtime_ready: bool = False


__all__ = [
    "EcosystemRuntimeInfo",
    "EcosystemRuntimeInstallResult",
]
