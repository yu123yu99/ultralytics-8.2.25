"""Child-process entry point for cancellable GUI model exports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import traceback

from .export_runtime import ExportJobRequest, execute_staged_export
from .export_subprocess_protocol import encode_export_protocol_line


def _emit(kind: str, payload: dict[str, object]) -> None:
    print(encode_export_protocol_line(kind, payload), flush=True)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run one staged model export")
    parser.add_argument("--payload", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        payload_path = Path(args.payload).expanduser().resolve(strict=True)
        raw_payload = json.loads(payload_path.read_text(encoding="utf-8"))
        if not isinstance(raw_payload, dict):
            raise ValueError("export request payload must be an object")
        request = ExportJobRequest.from_payload(raw_payload)
        artifact = execute_staged_export(
            request,
            progress=lambda value, message: _emit(
                "progress", {"value": value, "message": message}
            ),
        )
        _emit(
            "result",
            {
                "staged_path": str(artifact.path),
                "destination_name": artifact.destination_name,
            },
        )
        return 0
    except Exception as exc:
        _emit("error", {"message": str(exc), "type": type(exc).__name__})
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
