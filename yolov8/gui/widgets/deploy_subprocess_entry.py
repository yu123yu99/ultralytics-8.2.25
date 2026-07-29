"""Child-process entry point for cancellable GUI deployment jobs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import traceback

from .deploy_runtime import DeploymentJobRequest, execute_staged_deployment
from .deploy_subprocess_protocol import encode_deploy_protocol_line


def _emit(kind: str, payload: dict[str, object]) -> None:
    print(encode_deploy_protocol_line(kind, payload), flush=True)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run one staged deployment job")
    parser.add_argument("--payload", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        payload_path = Path(args.payload).expanduser().resolve(strict=True)
        raw_payload = json.loads(payload_path.read_text(encoding="utf-8"))
        if not isinstance(raw_payload, dict):
            raise ValueError("deployment request payload must be an object")
        request = DeploymentJobRequest.from_payload(raw_payload)
        artifacts = execute_staged_deployment(
            request,
            progress=lambda value, message: _emit(
                "progress", {"value": value, "message": message}
            ),
        )
        if artifacts.verification is not None:
            _emit("verification", artifacts.verification)
            if artifacts.verification.get("status") != "success":
                summary = str(
                    artifacts.verification.get("summary")
                    or "deployment package verification failed"
                )
                _emit("error", {"message": summary, "type": "VerificationError"})
                return 2
        _emit(
            "result",
            {
                "staged_package_dir": str(artifacts.package_dir),
                "staged_archive_path": (
                    str(artifacts.archive_path) if artifacts.archive_path else ""
                ),
                "size_bytes": artifacts.size_bytes,
            },
        )
        return 0
    except Exception as exc:
        _emit("error", {"message": str(exc), "type": type(exc).__name__})
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
