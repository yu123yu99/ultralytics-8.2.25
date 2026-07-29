"""Cancellation-aware source indexing for semantic dataset versions."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from yolov8.data.dataset_version_contracts import DatasetVersionCancelled
from yolov8.utils.common.hashing import create_hasher
from yolov8.utils.data.image_extensions import iter_image_files


def check_cancel(should_cancel: Callable[[], bool] | None) -> None:
    if should_cancel is not None and should_cancel():
        raise DatasetVersionCancelled("Dataset version operation was cancelled")


def _scan_cancel_adapter(should_cancel: Callable[[], bool]) -> bool:
    check_cancel(should_cancel)
    return False


def _images(
    directory: str | Path,
    *,
    recursive: bool,
    should_cancel: Callable[[], bool] | None,
) -> list[Path]:
    return iter_image_files(
        directory,
        recursive=recursive,
        should_cancel=(
            None
            if should_cancel is None
            else lambda: _scan_cancel_adapter(should_cancel)
        ),
    )


def iter_label_files(
    directory: str | Path,
    should_cancel: Callable[[], bool] | None = None,
) -> list[Path]:
    root = Path(directory)
    if not root.exists():
        return []
    files: list[Path] = []
    for path in root.rglob("*.txt"):
        check_cancel(should_cancel)
        if path.is_file():
            files.append(path)
    return sorted(files, key=lambda path: path.relative_to(root).as_posix())


def _update_file_hash(
    hasher,
    path: Path,
    chunk_bytes: int,
    should_cancel: Callable[[], bool] | None,
) -> None:
    with path.open("rb") as stream:
        while True:
            check_cancel(should_cancel)
            chunk = stream.read(chunk_bytes)
            if not chunk:
                return
            hasher.update(chunk)


def calculate_dataset_hash(
    images_dir: str,
    labels_dir: str,
    classes_file: str | None,
    *,
    chunk_bytes: int,
    should_cancel: Callable[[], bool] | None = None,
) -> str:
    hasher = create_hasher()
    images_root = Path(images_dir)
    if images_root.exists():
        for path in _images(
            images_root,
            recursive=True,
            should_cancel=should_cancel,
        ):
            check_cancel(should_cancel)
            hasher.update(
                path.relative_to(images_root).as_posix().encode("utf-8", errors="ignore")
            )
            _update_file_hash(hasher, path, chunk_bytes, should_cancel)

    labels_root = Path(labels_dir)
    if labels_root.exists():
        for path in iter_label_files(labels_root, should_cancel):
            check_cancel(should_cancel)
            hasher.update(
                path.relative_to(labels_root).as_posix().encode("utf-8", errors="ignore")
            )
            _update_file_hash(hasher, path, chunk_bytes, should_cancel)

    classes_path = Path(classes_file) if classes_file else None
    if classes_path and classes_path.is_file():
        check_cancel(should_cancel)
        hasher.update(b"classes_file")
        _update_file_hash(hasher, classes_path, chunk_bytes, should_cancel)
    return hasher.hexdigest()


def count_image_files(
    directory: str | Path,
    *,
    recursive: bool = False,
    should_cancel: Callable[[], bool] | None = None,
) -> int:
    return len(
        _images(
            directory,
            recursive=recursive,
            should_cancel=should_cancel,
        )
    )


def count_label_files(
    directory: str | Path,
    *,
    recursive: bool = False,
    should_cancel: Callable[[], bool] | None = None,
) -> int:
    if recursive:
        return len(iter_label_files(directory, should_cancel))
    root = Path(directory)
    if not root.exists():
        return 0
    count = 0
    for path in root.glob("*.txt"):
        check_cancel(should_cancel)
        if path.is_file():
            count += 1
    return count


def load_classes(
    classes_file: str | None,
    should_cancel: Callable[[], bool] | None = None,
) -> list[str]:
    if classes_file is None:
        return []
    check_cancel(should_cancel)
    path = Path(classes_file)
    if not path.is_file():
        raise FileNotFoundError(f"Classes file does not exist: {path}")
    classes = [
        line.strip()
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    check_cancel(should_cancel)
    return classes


__all__ = [
    "calculate_dataset_hash",
    "check_cancel",
    "count_image_files",
    "count_label_files",
    "iter_label_files",
    "load_classes",
]
