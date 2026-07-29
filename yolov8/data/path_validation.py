"""Shared validation for configurable dataset artifact names."""

from __future__ import annotations

from typing import Any


_WINDOWS_RESERVED_STEMS = frozenset(
    {"con", "prn", "aux", "nul"}
    | {f"com{index}" for index in range(1, 10)}
    | {f"lpt{index}" for index in range(1, 10)}
)
_WINDOWS_INVALID_CHARS = frozenset('<>:"/\\|?*')


def validate_configured_filename(value: Any, setting_name: str) -> str:
    """Return a portable single filename or raise a setting-specific error."""
    message = f"{setting_name} must be a safe filename"
    if not isinstance(value, str):
        raise ValueError(message)
    parsed = value.strip()
    if (
        not parsed
        or parsed in {".", ".."}
        or parsed[-1] in {".", " "}
        or any(ord(character) < 32 for character in parsed)
        or any(character in _WINDOWS_INVALID_CHARS for character in parsed)
        or parsed.split(".", maxsplit=1)[0].casefold() in _WINDOWS_RESERVED_STEMS
    ):
        raise ValueError(message)
    return parsed


__all__ = ["validate_configured_filename"]
