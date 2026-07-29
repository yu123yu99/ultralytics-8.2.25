"""Deterministic count allocation for dataset splits."""

from __future__ import annotations

import math
import random
from typing import Any, Sequence


def validate_split_rates(
    train_rate: float,
    val_rate: float,
    test_rate: float,
) -> tuple[float, float, float]:
    try:
        rates = (float(train_rate), float(val_rate), float(test_rate))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("split rates must be numeric") from exc
    if not all(math.isfinite(rate) for rate in rates):
        raise ValueError("split rates must be finite")
    if any(rate < 0.0 or rate > 1.0 for rate in rates):
        raise ValueError("split rates must be non-negative and at most 1.0")
    total = sum(rates)
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(f"split rates must sum to 1.0, got {total}")
    return rates


def allocate_split_counts(
    total_count: int,
    rates: tuple[float, float, float],
    minimum_per_nonzero_split: int,
) -> tuple[int, int, int]:
    positive = [index for index, rate in enumerate(rates) if rate > 0.0]
    minimum = minimum_per_nonzero_split
    if total_count < minimum * len(positive):
        raise ValueError(
            "Dataset is too small for the configured non-zero splits: "
            f"{total_count} pairs for {len(positive)} splits"
        )
    raw = [rate * total_count for rate in rates]
    counts = [math.floor(value) for value in raw]
    remainder = total_count - sum(counts)
    ranked = sorted(
        positive,
        key=lambda index: (-(raw[index] - counts[index]), index),
    )
    for index in ranked[:remainder]:
        counts[index] += 1

    deficits = [index for index in positive if counts[index] < minimum]
    for recipient in deficits:
        needed = minimum - counts[recipient]
        donors = sorted(
            positive,
            key=lambda index: (-(counts[index] - minimum), index),
        )
        for donor in donors:
            available = max(0, counts[donor] - minimum)
            transfer = min(available, needed)
            counts[donor] -= transfer
            counts[recipient] += transfer
            needed -= transfer
            if needed == 0:
                break
        if needed:
            raise ValueError("Unable to satisfy minimum split allocation")
    return counts[0], counts[1], counts[2]


def split_records(
    records: Sequence[Any],
    rates: tuple[float, float, float],
    *,
    random_seed: int,
    minimum_per_nonzero_split: int,
) -> tuple[list[Any], list[Any], list[Any]]:
    shuffled = list(records)
    random.Random(random_seed).shuffle(shuffled)
    train_count, val_count, test_count = allocate_split_counts(
        len(shuffled),
        rates,
        minimum_per_nonzero_split,
    )
    train_end = train_count
    val_end = train_end + val_count
    result = (
        shuffled[:train_end],
        shuffled[train_end:val_end],
        shuffled[val_end : val_end + test_count],
    )
    if sum(len(group) for group in result) != len(shuffled):
        raise RuntimeError("Split allocation did not consume every matched pair")
    return result


__all__ = ["allocate_split_counts", "split_records", "validate_split_rates"]
