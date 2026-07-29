"""Deterministic and transactional merging for paired YOLO datasets."""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import yaml

from yolov8.data.dataset_merge_config import DatasetMergeSettings
from yolov8.data.dataset_split_store import DatasetSplitStore, SplitArtifact
from yolov8.utils.common.hashing import hash_file, hash_text
from yolov8.utils.data.image_extensions import iter_image_files


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _MergePair:
    key: str
    split: str
    alias: str
    image_source: Path
    label_source: Path
    image_relative: Path
    label_relative: Path
    image_size: int
    label_size: int
    image_mtime_ns: int
    label_mtime_ns: int
    image_sha256: str
    label_sha256: str

    def artifact(self) -> SplitArtifact:
        return SplitArtifact(
            key=self.key,
            split=self.split,
            image_source=self.image_source,
            label_source=self.label_source,
            image_relative=Path(self.alias) / self.image_relative,
            label_relative=Path(self.alias) / self.label_relative,
            image_size=self.image_size,
            label_size=self.label_size,
            image_mtime_ns=self.image_mtime_ns,
            label_mtime_ns=self.label_mtime_ns,
            image_sha256=self.image_sha256,
            label_sha256=self.label_sha256,
        )


class DatasetMerger:
    """Validate, stage, and atomically install two paired YOLO datasets."""

    def __init__(
        self,
        dataset_a: str | Path,
        dataset_b: str | Path,
        output_dir: str | Path,
        *,
        cfg: Any = None,
        overwrite: bool | None = None,
        use_hardlinks: bool | None = None,
        store: DatasetSplitStore | None = None,
    ) -> None:
        self.dataset_roots = (
            Path(dataset_a).expanduser(),
            Path(dataset_b).expanduser(),
        )
        self.output_dir = Path(output_dir).expanduser()
        self.cfg = cfg
        self.settings = DatasetMergeSettings.from_config(cfg)
        self.overwrite = (
            self.settings.overwrite if overwrite is None else bool(overwrite)
        )
        self.use_hardlinks = (
            self.settings.use_hardlinks
            if use_hardlinks is None
            else bool(use_hardlinks)
        )
        self.store = store or DatasetSplitStore()
        self.logger = logger

    @staticmethod
    def _is_within(path: Path, root: Path) -> bool:
        try:
            path.relative_to(root)
            return True
        except ValueError:
            return False

    @staticmethod
    def _relative_key(path: Path) -> str:
        return path.with_suffix("").as_posix()

    def _validate_roots(self) -> tuple[Path, Path, Path]:
        roots = tuple(root.resolve(strict=True) for root in self.dataset_roots)
        if not all(root.is_dir() for root in roots):
            raise ValueError("Dataset merge sources must be directories")
        first, second = roots
        if (
            first == second
            or self._is_within(first, second)
            or self._is_within(second, first)
        ):
            raise ValueError("Dataset merge sources cannot overlap")
        output = self.output_dir.resolve()
        for source in roots:
            if (
                output == source
                or self._is_within(output, source)
                or self._is_within(source, output)
            ):
                raise ValueError(
                    "Merge output and source directories cannot contain one another"
                )
        return first, second, output

    def _resolve_split_dirs(
        self,
        root: Path,
        split: str,
    ) -> tuple[Path, Path] | None:
        layouts = (
            (root / split / "images", root / split / "labels"),
            (root / "images" / split, root / "labels" / split),
        )
        complete = [pair for pair in layouts if pair[0].is_dir() and pair[1].is_dir()]
        partial = [
            pair
            for pair in layouts
            if pair[0].exists() != pair[1].exists()
        ]
        if partial:
            raise ValueError(
                f"Split {split!r} has an image/label directory mismatch in {root}"
            )
        if len(complete) > 1:
            raise ValueError(f"Split {split!r} has ambiguous layouts in {root}")
        return complete[0] if complete else None

    def _index_paths(
        self,
        image_dir: Path,
        label_dir: Path,
    ) -> tuple[dict[str, Path], dict[str, Path], list[str], list[str]]:
        image_files = iter_image_files(
            image_dir,
            recursive=self.settings.recursive,
            config=self.cfg,
        )
        if len(image_files) > self.settings.max_source_files:
            raise ValueError("Merge image count exceeds the configured limit")
        image_index: dict[str, Path] = {}
        duplicate_images: list[str] = []
        for path in image_files:
            relative = path.relative_to(image_dir)
            key = self._relative_key(relative).casefold()
            if key in image_index:
                duplicate_images.append(self._relative_key(relative))
                continue
            image_index[key] = relative

        iterator = (
            label_dir.rglob("*")
            if self.settings.recursive
            else label_dir.glob("*")
        )
        label_files = sorted(
            path
            for path in iterator
            if path.is_file()
            and path.suffix.casefold() == self.settings.label_extension
        )
        if len(label_files) > self.settings.max_source_files:
            raise ValueError("Merge label count exceeds the configured limit")
        label_index: dict[str, Path] = {}
        duplicate_labels: list[str] = []
        for path in label_files:
            relative = path.relative_to(label_dir)
            key = self._relative_key(relative).casefold()
            if key in label_index:
                duplicate_labels.append(self._relative_key(relative))
                continue
            label_index[key] = relative
        return image_index, label_index, duplicate_images, duplicate_labels

    def _safe_source(self, path: Path, root: Path) -> Path:
        resolved = path.resolve(strict=True)
        if not self._is_within(resolved, root) or not resolved.is_file():
            raise ValueError(f"Merge source escapes its dataset root: {path}")
        return resolved

    def _snapshot_pair(
        self,
        *,
        split: str,
        alias: str,
        image_dir: Path,
        label_dir: Path,
        image_relative: Path,
        label_relative: Path,
    ) -> _MergePair:
        image_source = self._safe_source(
            image_dir / image_relative,
            image_dir.resolve(strict=True),
        )
        label_source = self._safe_source(
            label_dir / label_relative,
            label_dir.resolve(strict=True),
        )
        image_stat = image_source.stat()
        label_stat = label_source.stat()
        image_sha256 = hash_file(image_source)
        label_sha256 = hash_file(label_source)
        current_image = image_source.stat()
        current_label = label_source.stat()
        if (
            current_image.st_size != image_stat.st_size
            or current_image.st_mtime_ns != image_stat.st_mtime_ns
            or current_label.st_size != label_stat.st_size
            or current_label.st_mtime_ns != label_stat.st_mtime_ns
        ):
            raise OSError(f"Merge source changed while indexing: {image_relative}")
        output_label = image_relative.with_suffix(self.settings.label_extension)
        return _MergePair(
            key=f"{alias}/{split}/{self._relative_key(image_relative)}",
            split=split,
            alias=alias,
            image_source=image_source,
            label_source=label_source,
            image_relative=image_relative,
            label_relative=output_label,
            image_size=image_stat.st_size,
            label_size=label_stat.st_size,
            image_mtime_ns=image_stat.st_mtime_ns,
            label_mtime_ns=label_stat.st_mtime_ns,
            image_sha256=image_sha256,
            label_sha256=label_sha256,
        )

    def _collect_source(
        self,
        root: Path,
        alias: str,
        should_cancel: Callable[[], bool] | None = None,
    ) -> tuple[list[_MergePair], dict[str, Any]]:
        pairs: list[_MergePair] = []
        diagnostics: dict[str, Any] = {
            "unmatched_images": [],
            "unmatched_labels": [],
            "duplicate_images": [],
            "duplicate_labels": [],
            "split_counts": {},
        }
        indexed_images = 0
        indexed_labels = 0
        for split in self.settings.split_names:
            if should_cancel is not None and should_cancel():
                raise RuntimeError("Dataset merge was cancelled")
            directories = self._resolve_split_dirs(root, split)
            if directories is None:
                diagnostics["split_counts"][split] = 0
                continue
            image_dir, label_dir = directories
            images, labels, duplicate_images, duplicate_labels = self._index_paths(
                image_dir,
                label_dir,
            )
            indexed_images += len(images) + len(duplicate_images)
            indexed_labels += len(labels) + len(duplicate_labels)
            if max(indexed_images, indexed_labels) > self.settings.max_source_files:
                raise ValueError("Merge source file count exceeds the configured limit")
            common = sorted(set(images) & set(labels))
            unmatched_images = sorted(set(images) - set(labels))
            unmatched_labels = sorted(set(labels) - set(images))
            diagnostics["unmatched_images"].extend(
                f"{split}/{self._relative_key(images[key])}"
                for key in unmatched_images
            )
            diagnostics["unmatched_labels"].extend(
                f"{split}/{self._relative_key(labels[key])}"
                for key in unmatched_labels
            )
            diagnostics["duplicate_images"].extend(
                f"{split}/{value}" for value in duplicate_images
            )
            diagnostics["duplicate_labels"].extend(
                f"{split}/{value}" for value in duplicate_labels
            )
            for key in common:
                if should_cancel is not None and should_cancel():
                    raise RuntimeError("Dataset merge was cancelled")
                pairs.append(
                    self._snapshot_pair(
                        split=split,
                        alias=alias,
                        image_dir=image_dir,
                        label_dir=label_dir,
                        image_relative=images[key],
                        label_relative=labels[key],
                    )
                )
            diagnostics["split_counts"][split] = len(common)
        return pairs, diagnostics

    @staticmethod
    def _normalize_names(value: Any, source: Path) -> tuple[str, ...]:
        if isinstance(value, list):
            names = value
        elif isinstance(value, dict):
            try:
                keyed = {int(key): item for key, item in value.items()}
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid class mapping in {source}") from exc
            if sorted(keyed) != list(range(len(keyed))):
                raise ValueError(f"Class IDs must be contiguous in {source}")
            names = [keyed[index] for index in range(len(keyed))]
        else:
            raise ValueError(f"Dataset YAML has no valid names mapping: {source}")
        normalized = tuple(str(name).strip() for name in names)
        if not normalized or any(not name for name in normalized):
            raise ValueError(f"Dataset YAML has empty class names: {source}")
        if len(set(normalized)) != len(normalized):
            raise ValueError(f"Dataset YAML has duplicate class names: {source}")
        return normalized

    def _load_class_names(self, root: Path) -> tuple[tuple[str, ...] | None, str | None]:
        candidates = [
            root / filename
            for filename in self.settings.data_yaml_filenames
            if (root / filename).is_file()
        ]
        if not candidates:
            return None, None
        mappings: list[tuple[str, ...]] = []
        for candidate in candidates:
            try:
                payload = yaml.safe_load(candidate.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, yaml.YAMLError) as exc:
                raise ValueError(f"Invalid dataset YAML {candidate}: {exc}") from exc
            if not isinstance(payload, dict):
                raise ValueError(f"Dataset YAML must contain a mapping: {candidate}")
            mappings.append(self._normalize_names(payload.get("names"), candidate))
        if any(mapping != mappings[0] for mapping in mappings[1:]):
            raise ValueError(f"Dataset YAML files disagree on class names in {root}")
        return mappings[0], str(candidates[0])

    def _resolve_class_names(
        self,
        roots: tuple[Path, Path],
    ) -> tuple[tuple[str, ...] | None, list[str | None]]:
        loaded = [self._load_class_names(root) for root in roots]
        mappings = [item[0] for item in loaded]
        sources = [item[1] for item in loaded]
        if self.settings.require_data_yaml and any(mapping is None for mapping in mappings):
            raise ValueError("Both merge sources must provide a dataset YAML")
        known = [mapping for mapping in mappings if mapping is not None]
        if self.settings.require_matching_classes:
            if known and len(known) != len(mappings):
                raise ValueError(
                    "Class metadata is missing from one merge source"
                )
            if len(known) == 2 and known[0] != known[1]:
                raise ValueError("Merge source class mappings do not match")
        return (known[0] if known else None), sources

    @staticmethod
    def _artifact_record(artifact: SplitArtifact) -> dict[str, Any]:
        return {
            "key": artifact.key,
            "split": artifact.split,
            "image_source": str(artifact.image_source),
            "label_source": str(artifact.label_source),
            "image_output": artifact.image_output.as_posix(),
            "label_output": artifact.label_output.as_posix(),
            "image_size": artifact.image_size,
            "label_size": artifact.label_size,
            "image_mtime_ns": artifact.image_mtime_ns,
            "label_mtime_ns": artifact.label_mtime_ns,
            "image_sha256": artifact.image_sha256,
            "label_sha256": artifact.label_sha256,
        }

    def _data_yaml(self, class_names: tuple[str, ...] | None) -> bytes | None:
        if class_names is None:
            return None
        payload: dict[str, Any] = {"path": "."}
        for split in self.settings.split_names:
            payload[split] = f"{split}/images"
        payload["names"] = list(class_names)
        return yaml.safe_dump(
            payload,
            allow_unicode=True,
            sort_keys=False,
        ).encode("utf-8")

    def _failure(self, started_at: float, message: str) -> dict[str, Any]:
        self.logger.error("Dataset merge failed: %s", message)
        return {
            "success": False,
            "status": "failed",
            "error": message,
            "output_dir": str(self.output_dir.resolve()),
            "elapsed_seconds": time.monotonic() - started_at,
        }

    def merge(
        self,
        *,
        overwrite: bool | None = None,
        should_cancel: Callable[[], bool] | None = None,
        progress: Callable[[int, int], None] | None = None,
    ) -> dict[str, Any]:
        started_at = time.monotonic()
        try:
            if should_cancel is not None and should_cancel():
                raise RuntimeError("Dataset merge was cancelled")
            first, second, output = self._validate_roots()
            roots = (first, second)
            aliases = self.settings.source_aliases
            class_names, class_sources = self._resolve_class_names(roots)
            collected = [
                self._collect_source(root, alias, should_cancel)
                for root, alias in zip(roots, aliases)
            ]
            if any(not pairs for pairs, _ in collected):
                raise ValueError("Each merge source must contain at least one paired sample")
            diagnostics = {
                alias: details
                for alias, (_, details) in zip(aliases, collected)
            }
            if self.settings.fail_on_unmatched and any(
                details[key]
                for details in diagnostics.values()
                for key in (
                    "unmatched_images",
                    "unmatched_labels",
                    "duplicate_images",
                    "duplicate_labels",
                )
            ):
                raise ValueError(
                    "Merge sources contain unmatched or duplicate image-label stems"
                )

            pairs = [pair for source_pairs, _ in collected for pair in source_pairs]
            artifacts = [pair.artifact() for pair in pairs]
            records = [self._artifact_record(artifact) for artifact in artifacts]
            data_yaml = self._data_yaml(class_names)
            fingerprint_payload = {
                "schema_version": 1,
                "operation": "dataset_merge",
                "source_roots": [str(root) for root in roots],
                "source_aliases": list(aliases),
                "split_names": list(self.settings.split_names),
                "class_names": list(class_names or ()),
                "class_sources": class_sources,
                "data_yaml_sha256": (
                    hash_text(data_yaml.decode("utf-8")) if data_yaml else None
                ),
                "artifacts": records,
            }
            fingerprint = hash_text(
                json.dumps(fingerprint_payload, ensure_ascii=False, sort_keys=True)
            )
            created_at = datetime.now(timezone.utc).isoformat()
            manifest = {
                **fingerprint_payload,
                "created_at": created_at,
                "fingerprint": fingerprint,
            }
            split_counts = {
                split: sum(pair.split == split for pair in pairs)
                for split in self.settings.split_names
            }
            source_counts = {
                alias: len(source_pairs)
                for alias, (source_pairs, _) in zip(aliases, collected)
            }
            report: dict[str, Any] = {
                "schema_version": 1,
                "operation": "dataset_merge",
                "status": "ok",
                "created_at": created_at,
                "fingerprint": fingerprint,
                "output_dir": str(output),
                "total_pairs": len(pairs),
                "split_counts": split_counts,
                "source_counts": source_counts,
                "source_diagnostics": diagnostics,
                "class_names": list(class_names or ()),
                "data_yaml_created": data_yaml is not None,
                "use_hardlinks": self.use_hardlinks,
            }
            replace_existing = self.overwrite if overwrite is None else bool(overwrite)
            if output.exists() and self.settings.reuse_if_unchanged:
                valid, reason, existing_report = self.store.validate_existing(
                    output,
                    self.settings.manifest_filename,
                    fingerprint,
                )
                if valid:
                    return {
                        **(existing_report or report),
                        "success": True,
                        "status": "unchanged",
                        "manifest_file": str(
                            output / self.settings.manifest_filename
                        ),
                        "report_file": str(output / self.settings.report_filename),
                    }
                if not replace_existing and any(output.iterdir()):
                    return self._failure(started_at, reason)

            def emit_progress(index: int, total: int) -> None:
                if progress is not None:
                    progress(index, total)
                if index == total or index % self.settings.progress_interval == 0:
                    self.logger.info("Dataset merge progress: %s/%s", index, total)

            additional_files = (
                {Path(self.settings.data_yaml_filename): data_yaml}
                if data_yaml is not None
                else None
            )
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
                additional_files=additional_files,
                should_cancel=should_cancel,
                progress=emit_progress,
            )
            return {
                **report,
                "success": True,
                "status": "ok",
                "manifest_file": str(output / self.settings.manifest_filename),
                "report_file": str(output / self.settings.report_filename),
            }
        except Exception as exc:
            return self._failure(started_at, str(exc))


def merge_datasets(
    dataset_a: str | Path,
    dataset_b: str | Path,
    output_dir: str | Path,
    *,
    cfg: Any = None,
    overwrite: bool | None = None,
    use_hardlinks: bool | None = None,
    should_cancel: Callable[[], bool] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    return DatasetMerger(
        dataset_a,
        dataset_b,
        output_dir,
        cfg=cfg,
        overwrite=overwrite,
        use_hardlinks=use_hardlinks,
    ).merge(
        overwrite=overwrite,
        should_cancel=should_cancel,
        progress=progress,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Merge two paired YOLO datasets")
    parser.add_argument("--dataset-a", required=True)
    parser.add_argument("--dataset-b", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--overwrite",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--hardlinks",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    result = merge_datasets(
        args.dataset_a,
        args.dataset_b,
        args.output,
        overwrite=args.overwrite,
        use_hardlinks=args.hardlinks,
    )
    if not result.get("success"):
        logger.error("Dataset merge failed: %s", result.get("error", result))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["DatasetMerger", "main", "merge_datasets"]
