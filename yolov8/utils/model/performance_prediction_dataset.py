"""Resolve an evidence-based training image count from a YOLO dataset YAML."""

from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml

from yolov8.utils.data.image_extensions import iter_image_files


def _is_url(value: str) -> bool:
    return urlparse(value).scheme.lower() in {"http", "https"}


def _candidate_roots(yaml_path: Path, dataset_root: Any) -> list[Path]:
    if dataset_root in (None, ""):
        return [yaml_path.parent.resolve()]
    root = Path(str(dataset_root)).expanduser()
    if root.is_absolute():
        return [root.resolve()]
    return list(
        dict.fromkeys(
            [
                (yaml_path.parent / root).resolve(),
                (Path.cwd() / root).resolve(),
            ]
        )
    )


def _count_summary(yaml_path: Path) -> int | None:
    summary_path = yaml_path.parent / "build_summary.json"
    if not summary_path.is_file():
        return None
    try:
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        count = int(payload.get("images", {}).get("train", 0))
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError):
        return None
    return count if count > 0 else None


def _collect_path(
    path: Path,
    config: Any,
    collected: set[Path],
) -> bool:
    if path.is_dir():
        images = [
            item.resolve()
            for item in iter_image_files(path, recursive=True, config=config)
        ]
        collected.update(images)
        return bool(images)
    if path.is_file() and path.suffix.lower() == ".txt":
        valid_entry_found = False
        for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or _is_url(line):
                continue
            listed = Path(line).expanduser()
            if not listed.is_absolute():
                listed = path.parent / listed
            if not _collect_path(listed.resolve(), config, collected):
                raise FileNotFoundError(f"训练清单条目无效: {line}")
            valid_entry_found = True
        return valid_entry_found
    if path.is_file():
        images = [
            item.resolve()
            for item in iter_image_files(path, recursive=False, config=config)
        ]
        collected.update(images)
        return bool(images)
    return False


def _collect_entry(
    entry: Any,
    roots: list[Path],
    config: Any,
    collected: set[Path],
) -> None:
    if isinstance(entry, (list, tuple)):
        for item in entry:
            _collect_entry(item, roots, config, collected)
        return
    if not isinstance(entry, str) or not entry.strip():
        raise ValueError("数据集 train 条目必须是路径、路径列表或正整数")
    value = entry.strip()
    if _is_url(value):
        raise ValueError("远程 train 条目无法在训练前可靠统计")

    raw_path = Path(value).expanduser()
    candidates = (
        [raw_path.resolve()]
        if raw_path.is_absolute()
        else [(root / raw_path).resolve() for root in roots]
    )
    for candidate in candidates:
        resolved = False
        if glob.has_magic(str(candidate)):
            for match in glob.glob(str(candidate), recursive=True):
                resolved = (
                    _collect_path(Path(match).resolve(), config, collected)
                    or resolved
                )
        elif candidate.exists():
            resolved = _collect_path(candidate, config, collected)
        if resolved:
            return
    raise FileNotFoundError(f"无法解析训练数据路径: {value}")


def resolve_training_image_count(
    data_config: str | Path,
    *,
    config: Any,
) -> int:
    """Count actual train images, accepting an explicit verified count field."""

    yaml_path = Path(data_config).expanduser().resolve()
    if not yaml_path.is_file():
        raise FileNotFoundError(f"数据集配置不存在: {yaml_path}")
    try:
        payload = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ValueError(f"数据集配置无法解析: {yaml_path}") from exc
    if not isinstance(payload, dict):
        raise ValueError("数据集配置根节点必须是映射")

    declared_count = payload.get("train_count")
    if declared_count is not None:
        if isinstance(declared_count, bool):
            raise ValueError("train_count 必须是正整数")
        try:
            normalized_count = int(declared_count)
        except (TypeError, ValueError) as exc:
            raise ValueError("train_count 必须是正整数") from exc
        if normalized_count <= 0 or normalized_count != declared_count:
            raise ValueError("train_count 必须是正整数")
        return normalized_count

    summary_count = _count_summary(yaml_path)
    if summary_count is not None:
        return summary_count

    train_entry = payload.get("train")
    if isinstance(train_entry, int) and not isinstance(train_entry, bool):
        if train_entry <= 0:
            raise ValueError("train 必须是正整数")
        return train_entry

    collected: set[Path] = set()
    _collect_entry(
        train_entry,
        _candidate_roots(yaml_path, payload.get("path")),
        config,
        collected,
    )
    if not collected:
        raise ValueError("训练数据中没有可识别图像")
    return len(collected)


__all__ = ["resolve_training_image_count"]
