"""Small compatibility helpers for ops feature hub."""
from __future__ import annotations

import re
from datetime import timedelta
from pathlib import Path

from yolov8.utils.ops_feature_hub_compat_core import _ops_center_dir

_SENSITIVE_TEXT_EXTS = {".json", ".yaml", ".yml", ".txt", ".md", ".log", ".csv", ".ini", ".toml"}
_SENSITIVE_KEY_RE = re.compile(
    r"(?i)([\"']?(?:password|passwd|token|secret|api[_-]?key|webhook[_-]?url|webhook|username|smtp[_-]?user|smtp[_-]?pass|\u8d26\u53f7|\u5bc6\u7801|\u5bc6\u94a5|\u4ee4\u724c)[\"']?\s*[:=]\s*)([\"'][^\"']*[\"']|[^,\s}\]]+)"
)
_EMAIL_RE = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}(?![\w.+-])")
_URL_RE = re.compile(r"https?://[^\s\"'<>]+", re.IGNORECASE)
_WINDOWS_ABS_PATH_RE = re.compile(r"(?<![\w])([A-Za-z]:[\\/][^\r\n\"'<>|]+)")
_IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")

_OBSERVATION_WINDOWS = (
    ("30m", "\u0033\u0030 \u5206\u949f", timedelta(minutes=30)),
    ("2h", "\u0032 \u5c0f\u65f6", timedelta(hours=2)),
    ("24h", "\u0032\u0034 \u5c0f\u65f6", timedelta(hours=24)),
)


def _replace_and_count(text: str, pattern: re.Pattern, replacement) -> tuple[str, int]:
    count = 0

    def _repl(match):
        nonlocal count
        count += 1
        return replacement(match) if callable(replacement) else replacement

    return pattern.sub(_repl, text), count


def _redact_sensitive_text(text: str, *, project_root: Path | None = None) -> tuple[str, int]:
    """Redact local paths and sensitive values from diagnostic package text."""

    redacted = text
    total = 0
    if project_root is not None:
        for root_text in {str(project_root), project_root.as_posix()}:
            if root_text and root_text in redacted:
                total += redacted.count(root_text)
                redacted = redacted.replace(root_text, "\u003c\u9879\u76ee\u6839\u76ee\u5f55\u003e")
    redacted, count = _replace_and_count(
        redacted,
        _SENSITIVE_KEY_RE,
        lambda m: f"{m.group(1)}\"\u003c\u5df2\u8131\u654f\u003e\"",
    )
    total += count
    redacted, count = _replace_and_count(redacted, _URL_RE, "\u003c\u5916\u90e8\u5730\u5740\u5df2\u8131\u654f\u003e")
    total += count
    redacted, count = _replace_and_count(redacted, _EMAIL_RE, "\u003c\u90ae\u7bb1\u5df2\u8131\u654f\u003e")
    total += count
    redacted, count = _replace_and_count(redacted, _IP_RE, "\u003cIP\u5df2\u8131\u654f\u003e")
    total += count
    redacted, count = _replace_and_count(redacted, _WINDOWS_ABS_PATH_RE, "\u003c\u672c\u673a\u8def\u5f84\u003e")
    total += count
    return redacted, total


def _phase16_summary_path(root: Path, folder: str, item_id: str, suffix: str) -> Path:
    path = _ops_center_dir(root) / "governance" / folder
    path.mkdir(parents=True, exist_ok=True)
    return path / f"{item_id}.{suffix}"


def _phase16_write_markdown(path: Path, title: str, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join([f"# {title}", "", *lines]).rstrip() + "\n", encoding="utf-8")


__all__ = [
    "_SENSITIVE_TEXT_EXTS",
    "_SENSITIVE_KEY_RE",
    "_EMAIL_RE",
    "_URL_RE",
    "_WINDOWS_ABS_PATH_RE",
    "_IP_RE",
    "_OBSERVATION_WINDOWS",
    "_replace_and_count",
    "_redact_sensitive_text",
    "_phase16_summary_path",
    "_phase16_write_markdown",
]
