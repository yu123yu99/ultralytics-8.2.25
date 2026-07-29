#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Install support helpers for external YOLO ecosystem runtimes."""
from __future__ import annotations

from pathlib import Path
import subprocess
from typing import Callable

import yaml

from yolov8.utils.common.process_utils import prepare_subprocess_command
from yolov8.utils.common.runtime_paths import to_project_config_path
from yolov8.utils.yolo_ecosystem_runtime_constants import _CONFIG_KEY_MAP

def _project_root(project_root: str | Path | None = None) -> Path:
    return Path(project_root or Path.cwd()).resolve()


def _default_install_root(project_root: str | Path | None = None) -> Path:
    return _project_root(project_root) / "ecosystem_runtimes"


def _persist_runtime_dir(family: str, runtime_dir: str, config=None, project_root: str | Path | None = None) -> None:
    key = _CONFIG_KEY_MAP[family]
    stored_runtime_dir = to_project_config_path(runtime_dir, project_root=project_root)
    setter = getattr(config, "set", None) if config is not None else None
    saver = getattr(config, "save", None) if config is not None else None
    if callable(setter):
        setter(key, stored_runtime_dir)
        if callable(saver):
            saver()
        return
    root = _project_root(project_root)
    config_path = root / "config.yaml"
    if not config_path.exists():
        return
    data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    ecosystem_runtime = data.setdefault("ecosystem_runtime", {})
    family_cfg = ecosystem_runtime.setdefault(family, {})
    family_cfg["root"] = stored_runtime_dir
    config_path.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


def _run_capture_command(
    command: list[str],
    *,
    cwd: Path,
    on_step: Callable[[str], None] | None = None,
) -> str:
    if on_step is not None:
        on_step(f"执行命令：{' '.join(command)}")
    arguments = prepare_subprocess_command(command)
    result = subprocess.run(  # noqa: S603 - executable resolved above
        arguments,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=True,
        encoding="utf-8",
        errors="replace",
    )
    output = (result.stdout or "").strip()
    if result.stderr:
        output = f"{output}\n{result.stderr.strip()}".strip()
    return output


__all__ = [
    "_default_install_root",
    "_persist_runtime_dir",
    "_project_root",
    "_run_capture_command",
]
