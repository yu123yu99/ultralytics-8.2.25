#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Safe helpers for removing local artifacts from the Git index only."""

from __future__ import annotations

import json
import os
import subprocess
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

from yolov8.utils.common.process_utils import resolve_executable


CONFIG_ENV = "YOLOV8_REPO_HYGIENE_CONFIG"


@dataclass(frozen=True)
class CleanupConfig:
    roots: tuple[str, ...]
    globs: tuple[str, ...]
    require_gitignore_match: bool = True
    batch_size: int = 5000


@dataclass(frozen=True)
class CleanupPlan:
    repo_root: str
    configured_roots: tuple[str, ...]
    configured_globs: tuple[str, ...]
    tracked_candidates: int
    selected_paths: int
    skipped_not_ignored: int
    preview: tuple[str, ...]
    summary: dict[str, int]

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)


def default_config_path(repo_root: str | Path) -> Path:
    env_path = os.environ.get(CONFIG_ENV)
    if env_path:
        return Path(env_path).expanduser()
    return Path(repo_root) / "config" / "repo_hygiene.yaml"


def load_cleanup_config(path: str | Path) -> CleanupConfig:
    config_path = Path(path)
    payload = _load_yaml(config_path)
    section = payload.get("tracked_artifact_cleanup", {})
    if not isinstance(section, dict):
        section = {}

    roots = _as_tuple(section.get("roots"))
    globs = _as_tuple(section.get("globs"))
    batch_size = int(section.get("batch_size") or 5000)
    require_gitignore_match = bool(section.get("require_gitignore_match", True))
    return CleanupConfig(
        roots=roots,
        globs=globs,
        require_gitignore_match=require_gitignore_match,
        batch_size=max(batch_size, 1),
    )


def build_cleanup_plan(repo_root: str | Path, config: CleanupConfig) -> tuple[CleanupPlan, tuple[str, ...]]:
    root = Path(repo_root).resolve()
    candidates = _tracked_candidates(root, config)
    selected = candidates
    skipped_not_ignored = 0

    if config.require_gitignore_match:
        ignored = _git_check_ignored(root, candidates)
        selected = tuple(path for path in candidates if path in ignored)
        skipped_not_ignored = len(candidates) - len(selected)

    plan = CleanupPlan(
        repo_root=str(root),
        configured_roots=config.roots,
        configured_globs=config.globs,
        tracked_candidates=len(candidates),
        selected_paths=len(selected),
        skipped_not_ignored=skipped_not_ignored,
        preview=selected[:20],
        summary=_summarize_paths(selected),
    )
    return plan, selected


def remove_paths_from_index(repo_root: str | Path, paths: Sequence[str], batch_size: int) -> int:
    root = Path(repo_root).resolve()
    removed = 0
    for batch in _chunks(paths, max(int(batch_size), 1)):
        if not batch:
            continue
        payload = b"".join(path.encode("utf-8") + b"\0" for path in batch)
        _run_git(
            root,
            ["update-index", "--force-remove", "-z", "--stdin"],
            input_bytes=payload,
        )
        removed += len(batch)
    return removed


def run_cleanup(
    repo_root: str | Path,
    config_path: str | Path | None = None,
    *,
    apply: bool = False,
) -> tuple[CleanupPlan, int]:
    root = Path(repo_root).resolve()
    config = load_cleanup_config(config_path or default_config_path(root))
    plan, selected = build_cleanup_plan(root, config)
    removed = remove_paths_from_index(root, selected, config.batch_size) if apply else 0
    return plan, removed


def _tracked_candidates(repo_root: Path, config: CleanupConfig) -> tuple[str, ...]:
    pathspecs = [*config.roots, *config.globs]
    if not pathspecs:
        return ()
    output = _run_git(repo_root, ["ls-files", "-z", "--", *pathspecs])
    return tuple(path for path in _split_nul(output) if path)


def _git_check_ignored(repo_root: Path, paths: Sequence[str]) -> set[str]:
    if not paths:
        return set()
    output = _run_git(
        repo_root,
        ["check-ignore", "--no-index", "-z", "--stdin"],
        input_bytes=b"".join(path.encode("utf-8") + b"\0" for path in paths),
        allowed_return_codes={0, 1},
    )
    return set(_split_nul(output))


def _run_git(
    repo_root: Path,
    args: Sequence[str],
    *,
    input_bytes: bytes | None = None,
    allowed_return_codes: set[int] | None = None,
) -> bytes:
    git = resolve_executable("git")
    completed = subprocess.run(  # noqa: S603 - resolved executable, structured args
        [git, *args],
        cwd=repo_root,
        input=input_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    allowed = allowed_return_codes or {0}
    if completed.returncode not in allowed:
        stderr = completed.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git {' '.join(args)} failed with {completed.returncode}: {stderr}")
    return completed.stdout


def _load_yaml(path: Path) -> dict:
    import yaml

    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return data if isinstance(data, dict) else {}


def _as_tuple(value) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    return tuple(str(item) for item in value if str(item).strip())


def _split_nul(payload: bytes) -> tuple[str, ...]:
    return tuple(item.decode("utf-8", errors="replace") for item in payload.split(b"\0") if item)


def _chunks(paths: Sequence[str], size: int) -> Iterable[Sequence[str]]:
    for index in range(0, len(paths), size):
        yield paths[index : index + size]


def _summarize_paths(paths: Sequence[str]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for path in paths:
        parts = path.split("/")
        key = "/".join(parts[:2]) if len(parts) > 1 and parts[0] in {"datasets", "tests"} else parts[0]
        counts[key] += 1
    return dict(counts.most_common(20))


__all__ = [
    "CONFIG_ENV",
    "CleanupConfig",
    "CleanupPlan",
    "build_cleanup_plan",
    "default_config_path",
    "load_cleanup_config",
    "remove_paths_from_index",
    "run_cleanup",
]
