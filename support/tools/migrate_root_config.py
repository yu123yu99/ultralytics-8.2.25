#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
一次性迁移根目录 config.yaml 的小工具。

目标：
- 如果项目根目录存在 legacy 的 `config.yaml`，将其内容合并/迁移到 `yolov8/config.yaml`；
- 默认不覆盖已有 `yolov8/config.yaml` 字段，只在缺失时补充；
- 迁移完成后建议手动删除根目录 config.yaml（或交由 CI 脚本清理）。
"""

from __future__ import annotations

import shutil
from pathlib import Path

import yaml


def _load_yaml(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _deep_merge(base: dict, extra: dict) -> dict:
    """
    递归合并两个 dict：
    - 仅在 base 中不存在键时才从 extra 补充（保持现有 yolov8/config.yaml 为主）
    """
    for k, v in extra.items():
        if k not in base:
            base[k] = v
        elif isinstance(base[k], dict) and isinstance(v, dict):
            _deep_merge(base[k], v)
    return base


def migrate_root_config() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    legacy = repo_root / "config.yaml"
    target = repo_root / "yolov8" / "config.yaml"

    if not legacy.exists():
        print("No legacy config.yaml found in project root, nothing to migrate.")
        return

    if not target.exists():
        # 直接复制一份作为 yolov8/config.yaml
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(legacy, target)
        print(f"Copied legacy config.yaml to {target}")
        return

    legacy_cfg = _load_yaml(legacy)
    target_cfg = _load_yaml(target)

    before_keys = set(target_cfg.keys())
    merged = _deep_merge(target_cfg, legacy_cfg)
    after_keys = set(merged.keys())

    with target.open("w", encoding="utf-8") as f:
        yaml.safe_dump(merged, f, allow_unicode=True, sort_keys=False)

    added = sorted(list(after_keys - before_keys))
    print(f"Migrated legacy config.yaml into {target}")
    if added:
        print("New top-level keys merged from legacy config:", ", ".join(added))
    else:
        print("No new top-level keys were added; only nested defaults may have been filled.")

    print("You can now safely remove the legacy root config.yaml if no other tooling depends on it.")


if __name__ == "__main__":
    migrate_root_config()

