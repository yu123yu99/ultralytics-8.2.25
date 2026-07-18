#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
End-to-end sanity check for this repo.

Checks:
- Repository-root config selection independent of ambient process state
- YAML parse for selected config
- Required config keys (with alias support)
- Model weights existence
- Active dataset config existence + YAML parse when configured
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple


def _safe_yaml_load_text(text: str) -> Dict[str, Any]:
    import yaml

    data = yaml.safe_load(text) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping/dict, got: {type(data)}")
    return data


def _read_text(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="strict")


def _print_kv(k: str, v: Any) -> None:
    print(f"- {k}: {v}")


def _exists(p: Path) -> bool:
    try:
        return p.exists()
    except OSError:
        return False


def resolve_repo_root(script_path: Path | None = None) -> Path:
    """Resolve the repository root from this script's support/tools location."""
    return (script_path or Path(__file__)).resolve().parents[2]


def main() -> int:
    repo_root = resolve_repo_root()
    yolov8_dir = repo_root / "yolov8"

    # Ensure repo root is importable when running from subfolders (e.g. tools/)
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    print("== YOLOv8 Repo End-to-End Sanity Check ==")
    _print_kv("repo_root", repo_root)
    _print_kv("yolov8_dir", yolov8_dir)

    issues: List[str] = []
    warnings: List[str] = []

    try:
        from yolov8.utils.config import ConfigManager
    except Exception as e:
        print("[FATAL] Cannot import yolov8.utils.config.ConfigManager")
        print(f"  error: {e}")
        return 2

    cfg = ConfigManager(repo_root / "config.yaml")
    cfg_path = Path(getattr(cfg, "config_path", "config.yaml"))
    _print_kv("selected_config_path", cfg_path)
    _print_kv("selected_config_exists", _exists(cfg_path))

    if _exists(cfg_path):
        try:
            _safe_yaml_load_text(_read_text(cfg_path))
            _print_kv("selected_config_yaml_parse", "OK")
        except Exception as e:
            issues.append(f"Selected config YAML parse failed: {cfg_path} -> {e}")
            _print_kv("selected_config_yaml_parse", f"FAIL ({e})")
    else:
        issues.append(f"Selected config file does not exist: {cfg_path}")

    required: List[Tuple[str, Any]] = [
        ("paths.output", None),
        ("model.type", None),
        ("training.epochs", None),
        ("training.batch_size", None),
        ("training.learning_rate", None),
    ]

    print("\n== Key config values ==")
    for key, default in required:
        try:
            val = cfg.get(key, default=default)
        except Exception as e:
            val = None
            issues.append(f"Config get failed for {key}: {e}")
        _print_kv(key, val)
        if val in (None, ""):
            issues.append(f"Missing/empty config value: {key}")

    from yolov8.utils.dataset_registry import resolve_active_dataset_config

    data_config_raw = resolve_active_dataset_config(
        config=cfg,
        project_root=repo_root,
    )
    _print_kv("active_dataset_config", data_config_raw or "<not configured>")
    model_path_raw = (
        cfg.get("model.paths.train", default=None)
        or cfg.get("model.type", default=None)
        or cfg.get("model.path", default=None)
    )

    def resolve_path(raw: str | None) -> Path | None:
        if not raw:
            return None
        p = Path(str(raw))
        if p.is_absolute():
            return p
        return repo_root / p

    data_config_path = resolve_path(data_config_raw)
    model_path = resolve_path(model_path_raw)

    print("\n== File existence checks ==")
    _print_kv("data_config_path_resolved", data_config_path)
    _print_kv("data_config_exists", _exists(data_config_path) if data_config_path else False)
    _print_kv("model_path_resolved", model_path)
    _print_kv("model_exists", _exists(model_path) if model_path else False)

    if data_config_path is None:
        warnings.append("No active dataset configured; select one in the dataset page before training or validation")
    elif not _exists(data_config_path):
        issues.append(f"Dataset config not found: {data_config_path}")
    if not model_path or not _exists(model_path):
        issues.append(f"Model weights not found: {model_path}")

    if data_config_path and _exists(data_config_path):
        try:
            _safe_yaml_load_text(_read_text(data_config_path))
            _print_kv("data_config_yaml_parse", "OK")
        except Exception as e:
            issues.append(f"Dataset YAML parse failed: {data_config_path} -> {e}")
            _print_kv("data_config_yaml_parse", f"FAIL ({e})")

    print("\n== Result ==")
    if issues:
        print("FAIL")
        for i, msg in enumerate(issues, 1):
            print(f"{i}. {msg}")
        return 1

    print("PASS" if not warnings else "PASS (WITH WARNINGS)")
    for i, msg in enumerate(warnings, 1):
        print(f"{i}. {msg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
