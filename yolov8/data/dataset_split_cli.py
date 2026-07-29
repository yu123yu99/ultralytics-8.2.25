"""Command-line entry point for transactional dataset splitting."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from typing import Any

from yolov8.data.dataset_split_config import DatasetSplitSettings


logger = logging.getLogger(__name__)


def _runtime_config() -> Any:
    from yolov8.utils.common.env_config import get_config_manager

    return get_config_manager()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Split a paired YOLO dataset")
    parser.add_argument("--images", help="Source image directory")
    parser.add_argument("--labels", help="Source label directory")
    parser.add_argument("--output", help="Split output directory")
    parser.add_argument("--config", action="store_true", help="Use data_split configuration")
    parser.add_argument("--train-rate", type=float)
    parser.add_argument("--val-rate", type=float)
    parser.add_argument("--test-rate", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--hardlinks",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--overwrite",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    from yolov8.data.splitter import split_data

    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        runtime_config = _runtime_config()
        settings = DatasetSplitSettings.from_config(runtime_config)
        use_config = args.config
        images = settings.images_dir if use_config else str(args.images or "").strip()
        labels = settings.labels_dir if use_config else str(args.labels or "").strip()
        output = settings.output_dir if use_config else str(args.output or "").strip()
        if not images or not labels or not output:
            parser.print_usage()
            logger.error("Images, labels, and output paths are required")
            return 2
        result = split_data(
            images,
            labels,
            output,
            settings.train_rate if args.train_rate is None else args.train_rate,
            settings.val_rate if args.val_rate is None else args.val_rate,
            settings.test_rate if args.test_rate is None else args.test_rate,
            settings.random_seed if args.seed is None else args.seed,
            settings.use_hardlinks if args.hardlinks is None else args.hardlinks,
            cfg=runtime_config,
            overwrite=args.overwrite,
        )
        if not result.get("success"):
            logger.error("Dataset split failed: %s", result.get("error", result))
            return 1
        return 0
    except (OSError, ValueError) as exc:
        logger.error("Dataset split failed: %s", exc)
        return 1


__all__ = ["main"]
