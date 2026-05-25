"""Shared helpers for ops governance ledger modules."""

from __future__ import annotations

from typing import Any


class _LazyOpsFeatureHub:
    def __getattr__(self, name: str) -> Any:
        import yolov8.utils.ops_feature_hub as hub

        return getattr(hub, name)


_hub = _LazyOpsFeatureHub()


def _ops_search_text_variants(value: str) -> list[str]:
    text = str(value or "").strip()
    if not text:
        return []
    variants: list[str] = []

    def add(candidate: str) -> None:
        normalized = str(candidate or "").strip()
        if normalized and normalized not in variants:
            variants.append(normalized)

    add(text)
    for source_encoding, target_encoding in (
        ("utf-8", "gbk"),
        ("utf-8", "gb18030"),
        ("gbk", "utf-8"),
        ("gb18030", "utf-8"),
    ):
        try:
            add(text.encode(source_encoding, errors="ignore").decode(target_encoding, errors="ignore"))
        except Exception:
            continue
    for item in list(variants):
        if "?" in item:
            add(item.replace("?", ""))
    return variants


__all__ = ["_hub", "_ops_search_text_variants"]
