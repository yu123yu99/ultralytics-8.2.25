"""Source indexing and immutable snapshots for paired YOLO datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from yolov8.data.dataset_split_config import DatasetSplitSettings
from yolov8.data.dataset_split_store import SplitArtifact
from yolov8.utils.common.hashing import hash_file
from yolov8.utils.data.image_extensions import iter_image_files


CancelCheck = Callable[[], bool]
ProgressCallback = Callable[[int, int, str], None]


def _check_cancelled(should_cancel: CancelCheck | None) -> None:
    if should_cancel is not None and should_cancel():
        raise RuntimeError("Dataset operation was cancelled")


def relative_stem(path: Path) -> str:
    return path.with_suffix("").as_posix()


def case_stem(path: Path) -> str:
    return relative_stem(path).casefold()


def is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def safe_source_file(path: Path, root: Path) -> Path:
    resolved = path.resolve(strict=True)
    resolved_root = root.resolve(strict=True)
    if not is_within(resolved, resolved_root):
        raise ValueError(f"Source path escapes its dataset root: {path}")
    if not resolved.is_file():
        raise ValueError(f"Source path is not a file: {path}")
    return resolved


@dataclass(frozen=True)
class MatchedPair:
    key: str
    image_path: Path
    label_path: Path
    image_relative: Path
    label_relative: Path
    label_output_relative: Path
    image_size: int
    label_size: int
    image_mtime_ns: int
    label_mtime_ns: int
    image_sha256: str
    label_sha256: str

    def legacy_tuple(self) -> tuple[str, str, str]:
        return (
            self.key,
            self.image_relative.as_posix(),
            self.label_relative.as_posix(),
        )

    def artifact(self, split_name: str) -> SplitArtifact:
        return SplitArtifact(
            key=self.key,
            split=split_name,
            image_source=self.image_path,
            label_source=self.label_path,
            image_relative=self.image_relative,
            label_relative=self.label_output_relative,
            image_size=self.image_size,
            label_size=self.label_size,
            image_mtime_ns=self.image_mtime_ns,
            label_mtime_ns=self.label_mtime_ns,
            image_sha256=self.image_sha256,
            label_sha256=self.label_sha256,
        )


@dataclass(frozen=True)
class PairIndexResult:
    pairs: list[MatchedPair]
    unmatched_images: list[str]
    unmatched_labels: list[str]
    duplicate_images: list[str]
    duplicate_labels: list[str]


class DatasetPairIndexer:
    """Index paired files and capture content-verified source snapshots."""

    def __init__(
        self,
        image_root: Path,
        label_root: Path,
        settings: DatasetSplitSettings,
        *,
        config: Any = None,
        logger: Any = None,
    ) -> None:
        self.image_root = image_root
        self.label_root = label_root
        self.settings = settings
        self.config = config
        self.logger = logger

    def _index_images(
        self,
        should_cancel: CancelCheck | None,
    ) -> tuple[dict[str, Path], list[str]]:
        image_files = iter_image_files(
            self.image_root,
            recursive=self.settings.recursive,
            config=self.config,
            should_cancel=should_cancel,
        )
        if len(image_files) > self.settings.max_source_files:
            raise ValueError("Image count exceeds the configured source-file limit")
        indexed: dict[str, Path] = {}
        duplicates: list[str] = []
        for image_path in image_files:
            _check_cancelled(should_cancel)
            relative = image_path.relative_to(self.image_root)
            key = case_stem(relative)
            if key in indexed:
                duplicates.append(relative_stem(relative))
                if self.logger is not None:
                    self.logger.warning(
                        "Duplicate image stem ignored: %s -> %s",
                        relative_stem(relative),
                        relative,
                    )
                continue
            indexed[key] = relative
        return indexed, duplicates

    def _index_labels(
        self,
        should_cancel: CancelCheck | None,
    ) -> tuple[dict[str, Path], list[str]]:
        iterator = (
            self.label_root.rglob("*")
            if self.settings.recursive
            else self.label_root.glob("*")
        )
        ignored = set(self.settings.ignored_label_filenames)
        extension = self.settings.label_extension.casefold()
        labels: list[Path] = []
        for path in iterator:
            _check_cancelled(should_cancel)
            if (
                path.is_file()
                and path.suffix.casefold() == extension
                and path.name.casefold() not in ignored
            ):
                labels.append(path)
                if len(labels) > self.settings.max_source_files:
                    raise ValueError(
                        "Label count exceeds the configured source-file limit"
                    )
        labels.sort(
            key=lambda path: path.relative_to(self.label_root).as_posix().casefold()
        )
        indexed: dict[str, Path] = {}
        duplicates: list[str] = []
        for label_path in labels:
            _check_cancelled(should_cancel)
            relative = label_path.relative_to(self.label_root)
            key = case_stem(relative)
            if key in indexed:
                duplicates.append(relative_stem(relative))
                if self.logger is not None:
                    self.logger.warning(
                        "Duplicate label stem ignored: %s -> %s",
                        relative_stem(relative),
                        relative,
                    )
                continue
            indexed[key] = relative
        return indexed, duplicates

    def _snapshot_pair(
        self,
        image_relative: Path,
        label_relative: Path,
        *,
        key: str,
        should_cancel: CancelCheck | None,
    ) -> MatchedPair:
        _check_cancelled(should_cancel)
        image_path = safe_source_file(
            self.image_root / image_relative,
            self.image_root,
        )
        label_path = safe_source_file(
            self.label_root / label_relative,
            self.label_root,
        )
        image_stat = image_path.stat()
        label_stat = label_path.stat()
        image_sha256 = hash_file(image_path)
        _check_cancelled(should_cancel)
        label_sha256 = hash_file(label_path)
        _check_cancelled(should_cancel)
        current_image_stat = image_path.stat()
        current_label_stat = label_path.stat()
        if (
            current_image_stat.st_size != image_stat.st_size
            or current_image_stat.st_mtime_ns != image_stat.st_mtime_ns
            or current_label_stat.st_size != label_stat.st_size
            or current_label_stat.st_mtime_ns != label_stat.st_mtime_ns
        ):
            raise OSError(f"Source pair changed while it was being indexed: {key}")
        label_output_relative = image_relative.with_suffix(
            self.settings.label_extension
        )
        return MatchedPair(
            key=key,
            image_path=image_path,
            label_path=label_path,
            image_relative=image_relative,
            label_relative=label_relative,
            label_output_relative=label_output_relative,
            image_size=image_stat.st_size,
            label_size=label_stat.st_size,
            image_mtime_ns=image_stat.st_mtime_ns,
            label_mtime_ns=label_stat.st_mtime_ns,
            image_sha256=image_sha256,
            label_sha256=label_sha256,
        )

    def load(
        self,
        *,
        should_cancel: CancelCheck | None = None,
        progress: ProgressCallback | None = None,
    ) -> PairIndexResult:
        _check_cancelled(should_cancel)
        if not self.image_root.is_dir():
            raise ValueError(f"Image directory does not exist: {self.image_root}")
        if not self.label_root.is_dir():
            raise ValueError(f"Label directory does not exist: {self.label_root}")
        image_index, duplicate_images = self._index_images(should_cancel)
        label_index, duplicate_labels = self._index_labels(should_cancel)
        common_keys = sorted(set(image_index) & set(label_index))
        pairs: list[MatchedPair] = []
        total = len(common_keys)
        for index, folded_key in enumerate(common_keys, start=1):
            image_relative = image_index[folded_key]
            pair = self._snapshot_pair(
                image_relative,
                label_index[folded_key],
                key=relative_stem(image_relative),
                should_cancel=should_cancel,
            )
            pairs.append(pair)
            if progress is not None:
                progress(index, total, "index")
        unmatched_images = sorted(
            relative_stem(image_index[key])
            for key in set(image_index) - set(label_index)
        )
        unmatched_labels = sorted(
            relative_stem(label_index[key])
            for key in set(label_index) - set(image_index)
        )
        return PairIndexResult(
            pairs=pairs,
            unmatched_images=unmatched_images,
            unmatched_labels=unmatched_labels,
            duplicate_images=duplicate_images,
            duplicate_labels=duplicate_labels,
        )

    def from_legacy(
        self,
        record: tuple[Any, Any, Any],
        *,
        should_cancel: CancelCheck | None = None,
    ) -> MatchedPair:
        key, image_value, label_value = record
        return self._snapshot_pair(
            Path(str(image_value)),
            Path(str(label_value)),
            key=str(key),
            should_cancel=should_cancel,
        )


__all__ = [
    "CancelCheck",
    "DatasetPairIndexer",
    "MatchedPair",
    "PairIndexResult",
    "ProgressCallback",
    "case_stem",
    "is_within",
    "relative_stem",
    "safe_source_file",
]
