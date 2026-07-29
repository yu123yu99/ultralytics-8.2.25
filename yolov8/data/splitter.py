"""Deterministic and transactional YOLO dataset splitting."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Dict, List, Tuple

from yolov8.data.dataset_split_config import DatasetSplitSettings
from yolov8.data.dataset_split_allocation import (
    allocate_split_counts,
    split_records,
    validate_split_rates,
)
from yolov8.data.dataset_split_index import (
    DatasetPairIndexer,
    MatchedPair,
    ProgressCallback,
    case_stem,
    is_within,
    relative_stem,
    safe_source_file,
)
from yolov8.data.dataset_split_manifest import SPLIT_NAMES, build_split_plan
from yolov8.data.dataset_split_store import DatasetSplitStore, SplitArtifact
from yolov8.utils.data.image_extensions import iter_image_files


logger = logging.getLogger(__name__)
_SPLIT_NAMES = SPLIT_NAMES
_MatchedPair = MatchedPair


def _positive_int(value: Any, default: int = 1) -> int:
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    parsed = int(number)
    return parsed if parsed > 0 else default


def _coerce_split_rates(
    train_rate: float,
    val_rate: float,
    test_rate: float,
) -> Tuple[float, float, float]:
    """Backward-compatible alias for callers of the former private helper."""

    return validate_split_rates(train_rate, val_rate, test_rate)


def _build_stem_map(
    filenames: List[str],
    logger_obj: Any,
    file_kind: str,
) -> Tuple[Dict[str, str], List[str]]:
    """Build a deterministic compatibility map for flat filename lists."""

    stem_map: Dict[str, str] = {}
    duplicate_stems: List[str] = []
    for filename in sorted(filenames):
        stem = Path(filename).stem
        if stem in stem_map:
            duplicate_stems.append(stem)
            if logger_obj:
                logger_obj.warning(
                    "Duplicate %s stem ignored: %s -> %s",
                    file_kind,
                    stem,
                    filename,
                )
            continue
        stem_map[stem] = filename
    return stem_map, duplicate_stems


class DatasetSplitter:
    """Split paired YOLO images and labels without exposing partial output."""

    def __init__(
        self,
        file_path: str,
        label_path: str,
        output_path: str,
        use_hardlinks: bool | None = None,
        *,
        cfg: Any = None,
        overwrite: bool | None = None,
        store: DatasetSplitStore | None = None,
    ) -> None:
        self.file_path = Path(file_path).expanduser()
        self.label_path = Path(label_path).expanduser()
        self.output_path = Path(output_path).expanduser()
        self.settings = DatasetSplitSettings.from_config(cfg)
        self.use_hardlinks = (
            self.settings.use_hardlinks
            if use_hardlinks is None
            else bool(use_hardlinks)
        )
        self.overwrite = (
            self.settings.overwrite if overwrite is None else bool(overwrite)
        )
        self.cfg = cfg
        self.store = store or DatasetSplitStore()
        self.logger = logger
        self._total_splits = 0
        self._total_files_processed = 0
        self._total_split_time = 0.0
        self._successful_splits = 0
        self._failed_splits = 0
        self._last_pairs: list[_MatchedPair] = []
        self._duplicate_images: list[str] = []
        self._duplicate_labels: list[str] = []

    @staticmethod
    def _relative_key(path: Path) -> str:
        return relative_stem(path)

    @staticmethod
    def _case_key(path: Path) -> str:
        return case_stem(path)

    @staticmethod
    def _is_within(path: Path, root: Path) -> bool:
        return is_within(path, root)

    def _safe_source_file(self, path: Path, root: Path) -> Path:
        return safe_source_file(path, root)

    def _indexer(self) -> DatasetPairIndexer:
        return DatasetPairIndexer(
            self.file_path,
            self.label_path,
            self.settings,
            config=self.cfg,
            logger=self.logger,
        )

    def _load_pairs(
        self,
        *,
        should_cancel: Callable[[], bool] | None = None,
        progress: ProgressCallback | None = None,
    ) -> tuple[list[_MatchedPair], list[str], list[str]]:
        self.logger.info("Loading images: %s", self.file_path)
        if not self.file_path.is_dir():
            self.logger.error("Image directory does not exist: %s", self.file_path)
            return [], [], []
        self.logger.info("Loading labels: %s", self.label_path)
        if not self.label_path.is_dir():
            self.logger.error("Label directory does not exist: %s", self.label_path)
            return [], [], []

        indexed = self._indexer().load(
            should_cancel=should_cancel,
            progress=progress,
        )
        pairs = indexed.pairs
        unmatched_images = indexed.unmatched_images
        unmatched_labels = indexed.unmatched_labels
        self._duplicate_images = indexed.duplicate_images
        self._duplicate_labels = indexed.duplicate_labels
        self.logger.info("Matched image-label pairs: %s", len(pairs))
        if unmatched_images:
            self.logger.warning("Unmatched images: %s", len(unmatched_images))
        if unmatched_labels:
            self.logger.warning("Unmatched labels: %s", len(unmatched_labels))
        if self._duplicate_images:
            self.logger.warning("Duplicate image stems: %s", len(self._duplicate_images))
        if self._duplicate_labels:
            self.logger.warning("Duplicate label stems: %s", len(self._duplicate_labels))
        return pairs, unmatched_images, unmatched_labels

    def load_and_match_files(
        self,
        *,
        should_cancel: Callable[[], bool] | None = None,
        progress: ProgressCallback | None = None,
    ) -> Tuple[List[Tuple[str, str, str]], List[str], List[str]]:
        pairs, unmatched_images, unmatched_labels = self._load_pairs(
            should_cancel=should_cancel,
            progress=progress,
        )
        self._last_pairs = pairs
        return (
            [pair.legacy_tuple() for pair in pairs],
            unmatched_images,
            unmatched_labels,
        )

    def _allocate_counts(
        self,
        total_count: int,
        rates: tuple[float, float, float],
    ) -> tuple[int, int, int]:
        return allocate_split_counts(
            total_count,
            rates,
            self.settings.minimum_per_nonzero_split,
        )

    def split_data(
        self,
        matched_data: List,
        train_rate: float,
        val_rate: float,
        test_rate: float,
        random_seed: int | None = None,
    ) -> Tuple[List, List, List]:
        rates = _coerce_split_rates(train_rate, val_rate, test_rate)
        seed = self.settings.random_seed if random_seed is None else int(random_seed)
        train_data, val_data, test_data = split_records(
            matched_data,
            rates,
            random_seed=seed,
            minimum_per_nonzero_split=self.settings.minimum_per_nonzero_split,
        )
        self.logger.info(
            "Dataset allocation: train=%s, val=%s, test=%s, seed=%s",
            len(train_data),
            len(val_data),
            len(test_data),
            seed,
        )
        return train_data, val_data, test_data

    def _pair_from_legacy(self, record: tuple[Any, Any, Any]) -> _MatchedPair:
        return self._indexer().from_legacy(record)

    def _validate_output_location(self) -> Path:
        output = self.output_path.resolve()
        for source in (self.file_path.resolve(), self.label_path.resolve()):
            if (
                output == source
                or self._is_within(output, source)
                or self._is_within(source, output)
            ):
                raise ValueError(
                    "Split output and source directories cannot contain one another: "
                    f"{output}"
                )
        return output

    def _plan(
        self,
        assignments: dict[str, list[_MatchedPair]],
        rates: tuple[float, float, float],
        seed: int,
        unmatched_images: list[str],
        unmatched_labels: list[str],
    ) -> tuple[list[SplitArtifact], dict[str, Any], dict[str, Any]]:
        return build_split_plan(
            assignments,
            rates,
            seed,
            image_root=self.file_path,
            label_root=self.label_path,
            output_dir=self.output_path,
            unmatched_images=unmatched_images,
            unmatched_labels=unmatched_labels,
            duplicate_images=self._duplicate_images,
            duplicate_labels=self._duplicate_labels,
            use_hardlinks=self.use_hardlinks,
        )

    def _failure_result(
        self,
        started_at: float,
        message: str,
        *,
        unmatched_images: list[str] | None = None,
        unmatched_labels: list[str] | None = None,
    ) -> dict[str, Any]:
        elapsed = time.monotonic() - started_at
        self._total_split_time += elapsed
        self._failed_splits += 1
        self.logger.error("Dataset split failed: %s", message)
        return {
            "success": False,
            "status": "failed",
            "error": message,
            "matched_pairs": 0,
            "split_counts": {name: 0 for name in _SPLIT_NAMES},
            "unmatched_images": unmatched_images or [],
            "unmatched_labels": unmatched_labels or [],
            "output_dir": str(self.output_path.resolve()),
        }

    def _success_result(
        self,
        started_at: float,
        report: dict[str, Any],
        status: str,
    ) -> dict[str, Any]:
        elapsed = time.monotonic() - started_at
        self._total_split_time += elapsed
        self._successful_splits += 1
        matched_pairs = int(report["matched_pairs"])
        self._total_files_processed += matched_pairs
        return {
            **report,
            "success": True,
            "status": status,
            "manifest_file": str(
                self.output_path.resolve() / self.settings.manifest_filename
            ),
            "report_file": str(
                self.output_path.resolve() / self.settings.report_filename
            ),
        }

    def copy_split(
        self,
        split_data: List,
        split_name: str,
        *,
        overwrite: bool | None = None,
    ) -> dict[str, Any]:
        """Compatibility API that atomically commits one named split."""

        started_at = time.monotonic()
        self._total_splits += 1
        if split_name not in _SPLIT_NAMES:
            return self._failure_result(started_at, f"Unknown split name: {split_name}")
        try:
            self._validate_output_location()
            pairs = [self._pair_from_legacy(tuple(record)) for record in split_data]
            if not pairs:
                return self._failure_result(started_at, "Split contains no paired files")
            assignments = {name: [] for name in _SPLIT_NAMES}
            assignments[split_name] = pairs
            rates = tuple(
                1.0 if name == split_name else 0.0 for name in _SPLIT_NAMES
            )
            artifacts, manifest, report = self._plan(
                assignments,
                rates,  # type: ignore[arg-type]
                self.settings.random_seed,
                [],
                [],
            )
            self.store.commit(
                self.output_path,
                artifacts,
                manifest,
                report,
                manifest_filename=self.settings.manifest_filename,
                report_filename=self.settings.report_filename,
                overwrite=self.overwrite if overwrite is None else bool(overwrite),
                use_hardlinks=self.use_hardlinks,
                fallback_to_copy=self.settings.hardlink_fallback_to_copy,
                replace_attempts=self.settings.transaction_retry_attempts,
                replace_delay_seconds=(
                    self.settings.transaction_retry_delay_seconds
                ),
            )
            return self._success_result(started_at, report, "ok")
        except Exception as exc:
            return self._failure_result(started_at, str(exc))

    def split_dataset(
        self,
        train_rate: float | None = None,
        val_rate: float | None = None,
        test_rate: float | None = None,
        random_seed: int | None = None,
        verbose: bool = True,
        *,
        overwrite: bool | None = None,
        should_cancel: Callable[[], bool] | None = None,
        progress: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        """Plan, stage, validate, and atomically install a complete split."""

        started_at = time.monotonic()
        self._total_splits += 1
        rates = (
            self.settings.train_rate if train_rate is None else train_rate,
            self.settings.val_rate if val_rate is None else val_rate,
            self.settings.test_rate if test_rate is None else test_rate,
        )
        seed = self.settings.random_seed if random_seed is None else int(random_seed)
        try:
            normalized_rates = _coerce_split_rates(*rates)
            self._validate_output_location()
            matched_data, unmatched_images, unmatched_labels = (
                self.load_and_match_files(
                    should_cancel=should_cancel,
                    progress=progress,
                )
            )
            if not matched_data:
                return self._failure_result(
                    started_at,
                    "No matched image-label pairs were found",
                    unmatched_images=unmatched_images,
                    unmatched_labels=unmatched_labels,
                )
            if len(matched_data) > self.settings.max_source_files:
                return self._failure_result(
                    started_at,
                    "Matched pair count exceeds the configured limit",
                    unmatched_images=unmatched_images,
                    unmatched_labels=unmatched_labels,
                )
            if self.settings.fail_on_unmatched and (
                unmatched_images
                or unmatched_labels
                or self._duplicate_images
                or self._duplicate_labels
            ):
                return self._failure_result(
                    started_at,
                    "Dataset contains unmatched or duplicate image-label stems",
                    unmatched_images=unmatched_images,
                    unmatched_labels=unmatched_labels,
                )

            train_data, val_data, test_data = self.split_data(
                matched_data,
                *normalized_rates,
                random_seed=seed,
            )
            pair_by_key = {pair.key: pair for pair in self._last_pairs}
            assignments = {
                "train": [pair_by_key[record[0]] for record in train_data],
                "val": [pair_by_key[record[0]] for record in val_data],
                "test": [pair_by_key[record[0]] for record in test_data],
            }
            artifacts, manifest, report = self._plan(
                assignments,
                normalized_rates,
                seed,
                unmatched_images,
                unmatched_labels,
            )
            output = self.output_path.resolve()
            replace_existing = self.overwrite if overwrite is None else bool(overwrite)
            if output.exists() and self.settings.reuse_if_unchanged:
                valid, reason, existing_report = self.store.validate_existing(
                    output,
                    self.settings.manifest_filename,
                    manifest["fingerprint"],
                )
                if valid:
                    if verbose:
                        self.logger.info("Dataset split is unchanged: %s", output)
                    return self._success_result(
                        started_at,
                        existing_report or report,
                        "unchanged",
                    )
                if not replace_existing and any(output.iterdir()):
                    return self._failure_result(started_at, reason)

            def materialize_progress(index: int, total: int) -> None:
                if verbose and (
                    index == total
                    or index % self.settings.progress_interval == 0
                ):
                    self.logger.info("Split progress: %s/%s", index, total)
                if progress is not None:
                    progress(index, total, "materialize")

            self.store.commit(
                output,
                artifacts,
                manifest,
                report,
                manifest_filename=self.settings.manifest_filename,
                report_filename=self.settings.report_filename,
                overwrite=replace_existing,
                use_hardlinks=self.use_hardlinks,
                fallback_to_copy=self.settings.hardlink_fallback_to_copy,
                replace_attempts=self.settings.transaction_retry_attempts,
                replace_delay_seconds=(
                    self.settings.transaction_retry_delay_seconds
                ),
                should_cancel=should_cancel,
                progress=materialize_progress,
            )
            if verbose:
                self.logger.info("Dataset split completed: %s", output)
            return self._success_result(started_at, report, "ok")
        except Exception as exc:
            return self._failure_result(started_at, str(exc))

    def get_statistics(self) -> Dict[str, Any]:
        total = self._total_splits
        return {
            "total_splits": total,
            "successful_splits": self._successful_splits,
            "failed_splits": self._failed_splits,
            "success_rate": self._successful_splits / total if total else 0.0,
            "total_files_processed": self._total_files_processed,
            "total_split_time": self._total_split_time,
            "average_split_time": self._total_split_time / total if total else 0.0,
            "average_files_per_split": self._total_files_processed / total if total else 0.0,
        }

    def __enter__(self) -> "DatasetSplitter":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        self.logger.info("Dataset splitter closed")
        return False

    def reset_statistics(self) -> None:
        self._total_splits = 0
        self._total_files_processed = 0
        self._total_split_time = 0.0
        self._successful_splits = 0
        self._failed_splits = 0


def resolve_dataset_source_dirs(
    dataset_root: str | Path,
    *,
    cfg: Any = None,
) -> tuple[Path, Path]:
    """Resolve an unsplit dataset root into image and label directories."""

    root = Path(dataset_root).expanduser()
    if not root.is_dir():
        raise ValueError(f"Dataset root does not exist: {root}")
    images = root / "images"
    labels = root / "labels"
    if images.is_dir() and labels.is_dir():
        return images, labels
    if root.name.casefold() == "images" and (root.parent / "labels").is_dir():
        return root, root.parent / "labels"
    if any((root / name / "images").is_dir() for name in _SPLIT_NAMES):
        raise ValueError("Dataset root is already split; select an unsplit source")
    settings = DatasetSplitSettings.from_config(cfg)
    has_images = bool(iter_image_files(root, recursive=False, config=cfg))
    has_labels = any(
        path.is_file()
        and path.suffix.casefold() == settings.label_extension.casefold()
        and path.name.casefold() not in settings.ignored_label_filenames
        for path in root.iterdir()
    )
    if has_images and has_labels:
        return root, root
    raise ValueError("Dataset root must contain paired images and labels directories")


def split_data(
    file_path: str,
    label_path: str,
    new_file_path: str,
    train_rate: float | None = None,
    val_rate: float | None = None,
    test_rate: float | None = None,
    random_seed: int | None = None,
    use_hardlinks: bool | None = None,
    *,
    cfg: Any = None,
    overwrite: bool | None = None,
    should_cancel: Callable[[], bool] | None = None,
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    splitter = DatasetSplitter(
        file_path=file_path,
        label_path=label_path,
        output_path=new_file_path,
        use_hardlinks=use_hardlinks,
        cfg=cfg,
        overwrite=overwrite,
    )
    return splitter.split_dataset(
        train_rate=train_rate,
        val_rate=val_rate,
        test_rate=test_rate,
        random_seed=random_seed,
        overwrite=overwrite,
        should_cancel=should_cancel,
        progress=progress,
    )


def main(argv: Sequence[str] | None = None) -> int:
    from yolov8.data.dataset_split_cli import main as cli_main

    return cli_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DatasetSplitter",
    "_build_stem_map",
    "_coerce_split_rates",
    "_positive_int",
    "main",
    "resolve_dataset_source_dirs",
    "split_data",
    "validate_split_rates",
]
