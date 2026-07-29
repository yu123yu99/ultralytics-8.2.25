"""Protocol and configuration contract for cancellable GUI exports."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping


EXPORT_PROTOCOL_SCHEMA_VERSION = 1
EXPORT_REQUEST_FILENAME = "request.json"

_PROTOCOL_PREFIXES = {
    "progress": "__YOLOV8_EXPORT_PROGRESS__|",
    "result": "__YOLOV8_EXPORT_RESULT__|",
    "error": "__YOLOV8_EXPORT_ERROR__|",
}


@dataclass(frozen=True, slots=True)
class ExportProtocolMessage:
    kind: str
    payload: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ExportSubprocessSettings:
    poll_interval_seconds: float
    terminate_timeout_seconds: float
    output_max_chars: int
    staging_dir_name: str
    device: str

    @classmethod
    def from_config(cls, config: Any) -> "ExportSubprocessSettings":
        prefix = "gui.defaults.export_page"

        def required(name: str) -> Any:
            value = config.get(f"{prefix}.{name}", None)
            if value in (None, ""):
                raise KeyError(f"Missing export subprocess config: {prefix}.{name}")
            return value

        poll_interval_ms = int(required("process_poll_interval_ms"))
        terminate_timeout_ms = int(required("process_terminate_timeout_ms"))
        output_max_chars = int(required("subprocess_output_max_chars"))
        staging_dir_name = str(required("staging_dir_name")).strip()
        device = str(required("device")).strip()

        if poll_interval_ms <= 0:
            raise ValueError("export process poll interval must be positive")
        if terminate_timeout_ms < 0:
            raise ValueError("export process terminate timeout must not be negative")
        if output_max_chars <= 0:
            raise ValueError("export subprocess output limit must be positive")
        if (
            not staging_dir_name
            or staging_dir_name in {".", ".."}
            or Path(staging_dir_name).name != staging_dir_name
            or "/" in staging_dir_name
            or "\\" in staging_dir_name
        ):
            raise ValueError("export staging_dir_name must be one directory name")
        if not device:
            raise ValueError("export device must not be empty")

        return cls(
            poll_interval_seconds=poll_interval_ms / 1000.0,
            terminate_timeout_seconds=terminate_timeout_ms / 1000.0,
            output_max_chars=output_max_chars,
            staging_dir_name=staging_dir_name,
            device=device,
        )


def encode_export_protocol_line(kind: str, payload: Mapping[str, Any]) -> str:
    try:
        prefix = _PROTOCOL_PREFIXES[kind]
    except KeyError as exc:
        raise ValueError(f"unknown export protocol message kind: {kind}") from exc
    return prefix + json.dumps(
        dict(payload),
        ensure_ascii=False,
        separators=(",", ":"),
    )


def parse_export_protocol_line(line: str) -> ExportProtocolMessage | None:
    for kind, prefix in _PROTOCOL_PREFIXES.items():
        if not line.startswith(prefix):
            continue
        raw_payload = line[len(prefix) :]
        try:
            payload = json.loads(raw_payload)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid {kind} export protocol JSON") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"{kind} export protocol payload must be an object")
        return ExportProtocolMessage(kind=kind, payload=payload)
    return None


__all__ = [
    "EXPORT_PROTOCOL_SCHEMA_VERSION",
    "EXPORT_REQUEST_FILENAME",
    "ExportProtocolMessage",
    "ExportSubprocessSettings",
    "encode_export_protocol_line",
    "parse_export_protocol_line",
]
