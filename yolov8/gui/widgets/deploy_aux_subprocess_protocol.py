"""Protocol contract for cancellable deployment auxiliary jobs."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping


AUX_PROTOCOL_SCHEMA_VERSION = 1
AUX_REQUEST_FILENAME = "request.json"
AUX_JOB_KINDS = frozenset(
    {
        "trt_tune",
        "midas_export",
        "field_package",
        "site_backup",
        "site_verify",
        "site_preview",
        "site_restore",
        "upgrade_assistant",
    }
)

_PROTOCOL_PREFIXES = {
    "progress": "__YOLOV8_DEPLOY_AUX_PROGRESS__|",
    "result": "__YOLOV8_DEPLOY_AUX_RESULT__|",
    "error": "__YOLOV8_DEPLOY_AUX_ERROR__|",
}


@dataclass(frozen=True, slots=True)
class DeployAuxProtocolMessage:
    kind: str
    payload: dict[str, Any]


@dataclass(frozen=True, slots=True)
class DeployAuxSubprocessSettings:
    poll_interval_seconds: float
    terminate_timeout_seconds: float
    output_max_chars: int
    staging_dir_name: str

    @classmethod
    def from_config(cls, config: Any) -> "DeployAuxSubprocessSettings":
        prefix = "gui.defaults.deploy_page"

        def required(name: str) -> Any:
            value = config.get(f"{prefix}.{name}", None)
            if value in (None, ""):
                raise KeyError(f"Missing deploy auxiliary config: {prefix}.{name}")
            return value

        poll_interval_ms = int(required("process_poll_interval_ms"))
        terminate_timeout_ms = int(required("process_terminate_timeout_ms"))
        output_max_chars = int(required("subprocess_output_max_chars"))
        staging_dir_name = str(required("auxiliary_staging_dir_name")).strip()
        if poll_interval_ms <= 0:
            raise ValueError("deploy auxiliary poll interval must be positive")
        if terminate_timeout_ms < 0:
            raise ValueError("deploy auxiliary terminate timeout must not be negative")
        if output_max_chars <= 0:
            raise ValueError("deploy auxiliary output limit must be positive")
        if (
            not staging_dir_name
            or staging_dir_name in {".", ".."}
            or Path(staging_dir_name).name != staging_dir_name
            or "/" in staging_dir_name
            or "\\" in staging_dir_name
        ):
            raise ValueError("auxiliary_staging_dir_name must be one directory name")
        return cls(
            poll_interval_seconds=poll_interval_ms / 1000.0,
            terminate_timeout_seconds=terminate_timeout_ms / 1000.0,
            output_max_chars=output_max_chars,
            staging_dir_name=staging_dir_name,
        )


def encode_deploy_aux_protocol_line(kind: str, payload: Mapping[str, Any]) -> str:
    try:
        prefix = _PROTOCOL_PREFIXES[kind]
    except KeyError as exc:
        raise ValueError(f"unknown deploy auxiliary message kind: {kind}") from exc
    return prefix + json.dumps(
        dict(payload), ensure_ascii=False, separators=(",", ":")
    )


def parse_deploy_aux_protocol_line(line: str) -> DeployAuxProtocolMessage | None:
    for kind, prefix in _PROTOCOL_PREFIXES.items():
        if not line.startswith(prefix):
            continue
        try:
            payload = json.loads(line[len(prefix) :])
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid {kind} deploy auxiliary JSON") from exc
        if not isinstance(payload, dict):
            raise ValueError("deploy auxiliary protocol payload must be an object")
        return DeployAuxProtocolMessage(kind=kind, payload=payload)
    return None


__all__ = [
    "AUX_JOB_KINDS",
    "AUX_PROTOCOL_SCHEMA_VERSION",
    "AUX_REQUEST_FILENAME",
    "DeployAuxProtocolMessage",
    "DeployAuxSubprocessSettings",
    "encode_deploy_aux_protocol_line",
    "parse_deploy_aux_protocol_line",
]
