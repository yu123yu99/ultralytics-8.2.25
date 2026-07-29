"""Child-process entry point for deployment auxiliary jobs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import traceback

from .deploy_aux_runtime import DeployAuxJobRequest, execute_deploy_aux_job
from .deploy_aux_subprocess_protocol import encode_deploy_aux_protocol_line
from .deploy_ops_runtime import OPS_JOB_KINDS, execute_deploy_ops_job


def _emit(kind: str, payload: dict[str, object]) -> None:
    print(encode_deploy_aux_protocol_line(kind, payload), flush=True)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run one deployment auxiliary job")
    parser.add_argument("--payload", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        payload_path = Path(args.payload).expanduser().resolve(strict=True)
        payload = json.loads(payload_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("deploy auxiliary request payload must be an object")
        request = DeployAuxJobRequest.from_payload(payload)
        executor = (
            execute_deploy_ops_job
            if request.kind in OPS_JOB_KINDS
            else execute_deploy_aux_job
        )
        result = executor(
            request,
            progress=lambda value, message: _emit(
                "progress", {"value": value, "message": message}
            ),
        )
        _emit("result", result)
        return 0
    except Exception as exc:
        _emit("error", {"message": str(exc), "type": type(exc).__name__})
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
