"""Manifest and report planning for transactional dataset splits."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from yolov8.data.dataset_split_index import MatchedPair
from yolov8.data.dataset_split_store import SplitArtifact
from yolov8.utils.common.hashing import hash_text


SPLIT_NAMES = ("train", "val", "test")


def _manifest_record(artifact: SplitArtifact) -> dict[str, Any]:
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


def build_split_plan(
    assignments: Mapping[str, Sequence[MatchedPair]],
    rates: tuple[float, float, float],
    seed: int,
    *,
    image_root: Path,
    label_root: Path,
    output_dir: Path,
    unmatched_images: Sequence[str],
    unmatched_labels: Sequence[str],
    duplicate_images: Sequence[str],
    duplicate_labels: Sequence[str],
    use_hardlinks: bool,
) -> tuple[list[SplitArtifact], dict[str, Any], dict[str, Any]]:
    artifacts = [
        pair.artifact(split_name)
        for split_name in SPLIT_NAMES
        for pair in assignments[split_name]
    ]
    records = [_manifest_record(artifact) for artifact in artifacts]
    fingerprint_payload = {
        "schema_version": 2,
        "image_root": str(image_root.resolve()),
        "label_root": str(label_root.resolve()),
        "rates": list(rates),
        "random_seed": seed,
        "artifacts": records,
    }
    fingerprint = hash_text(
        json.dumps(fingerprint_payload, ensure_ascii=False, sort_keys=True)
    )
    created_at = datetime.now(timezone.utc).isoformat()
    counts = {name: len(assignments[name]) for name in SPLIT_NAMES}
    manifest = {
        **fingerprint_payload,
        "created_at": created_at,
        "fingerprint": fingerprint,
        "artifacts": records,
    }
    report = {
        "schema_version": 2,
        "created_at": created_at,
        "status": "ok",
        "fingerprint": fingerprint,
        "source_images": str(image_root.resolve()),
        "source_labels": str(label_root.resolve()),
        "output_dir": str(output_dir.resolve()),
        "matched_pairs": len(artifacts),
        "split_counts": counts,
        "rates": {"train": rates[0], "val": rates[1], "test": rates[2]},
        "random_seed": seed,
        "unmatched_images": list(unmatched_images),
        "unmatched_labels": list(unmatched_labels),
        "duplicate_images": list(duplicate_images),
        "duplicate_labels": list(duplicate_labels),
        "use_hardlinks": use_hardlinks,
    }
    return artifacts, manifest, report


__all__ = ["SPLIT_NAMES", "build_split_plan"]
