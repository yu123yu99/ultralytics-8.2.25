#!/usr/bin/env python3
"""Verify an installed wheel outside the source checkout."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from yolov8.deployment.isolated_install import (  # noqa: E402
    IsolatedInstallVerificationError,
    verify_isolated_install,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify a wheel in an isolated PySide6 runtime"
    )
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--target", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = verify_isolated_install(
            args.wheel,
            python_executable=args.python,
            target_root=args.target,
        )
    except IsolatedInstallVerificationError as exc:
        print(f"Isolated installation acceptance failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(asdict(result.report), ensure_ascii=False, indent=2))
    if result.artifacts_preserved:
        print(f"GUI launcher: {result.launcher_path}")
        print(f"Isolated installation acceptance passed: {result.target_root}")
    else:
        print(
            "Isolated installation acceptance passed; temporary artifacts were cleaned"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
