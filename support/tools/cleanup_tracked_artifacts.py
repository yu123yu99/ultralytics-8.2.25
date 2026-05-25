#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Command-line entry for removing ignored artifacts from the Git index."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    root = _project_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from yolov8.utils.common.repo_index_cleanup import default_config_path, run_cleanup

    parser = argparse.ArgumentParser(description="Remove ignored generated artifacts from the Git index only.")
    parser.add_argument("--repo-root", default=str(root), help="Repository root directory.")
    parser.add_argument("--config", default=None, help="Repo hygiene YAML config path.")
    parser.add_argument(
        "--apply", action="store_true", help="Apply index changes. Without this flag the command is a dry run."
    )
    parser.add_argument("--json", action="store_true", help="Print the cleanup plan as JSON.")
    args = parser.parse_args(argv)

    repo_root = Path(args.repo_root).resolve()
    config_path = Path(args.config).resolve() if args.config else default_config_path(repo_root)
    plan, removed = run_cleanup(repo_root, config_path, apply=args.apply)

    if args.json:
        print(plan.to_json())
        if args.apply:
            print(f'{{"removed_from_index": {removed}}}')
        return 0

    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"[{mode}] repo_root={plan.repo_root}")
    print(f"config={config_path}")
    print(f"tracked_candidates={plan.tracked_candidates}")
    print(f"selected_paths={plan.selected_paths}")
    print(f"skipped_not_ignored={plan.skipped_not_ignored}")
    if args.apply:
        print(f"removed_from_index={removed}")
    print("summary:")
    for key, count in plan.summary.items():
        print(f"  {key}: {count}")
    if plan.preview:
        print("preview:")
        for path in plan.preview:
            print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
