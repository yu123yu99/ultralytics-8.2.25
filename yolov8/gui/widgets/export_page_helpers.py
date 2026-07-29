#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cancellable subprocess worker used by the model export page."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import shutil
import sys
import threading
from typing import Any
from uuid import uuid4

from PySide6.QtCore import QThread, Signal

from yolov8.config.config_utils import GUIConfigManager
from yolov8.utils.common.streaming_subprocess import (
    StreamingSubprocessCancelled,
    StreamingSubprocessSettings,
    run_streaming_subprocess,
)

from .export_runtime import (
    ExportJobRequest,
    publish_export_artifact,
    valid_export_artifact,
)
from .export_subprocess_protocol import (
    EXPORT_REQUEST_FILENAME,
    ExportSubprocessSettings,
    parse_export_protocol_line,
)


logger = logging.getLogger(__name__)


class _ExportThread(QThread):
    progress_changed = Signal(int, str)
    result_ready = Signal(str)
    cancelled = Signal(str)
    error_occurred = Signal(str)

    def __init__(
        self,
        model_path: str,
        fmt: str,
        imgsz: int,
        half: bool,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.model_path = model_path
        self.fmt = fmt
        self.imgsz = imgsz
        self.half = half
        self._stop_event = threading.Event()

    def request_stop(self) -> None:
        self._stop_event.set()
        self.requestInterruption()

    def _stop_requested(self) -> bool:
        return self._stop_event.is_set() or self.isInterruptionRequested()

    def _build_subprocess_command(self, payload_path: Path) -> list[str]:
        return [
            sys.executable,
            "-u",
            "-m",
            "yolov8.gui.widgets.export_subprocess_entry",
            "--payload",
            str(payload_path),
        ]

    @staticmethod
    def _build_subprocess_environment(project_root: Path) -> dict[str, str]:
        env = os.environ.copy()
        current_pythonpath = env.get("PYTHONPATH", "").strip()
        env["PYTHONPATH"] = (
            str(project_root)
            if not current_pythonpath
            else os.pathsep.join((str(project_root), current_pythonpath))
        )
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        return env

    @staticmethod
    def _error_output(output: str, limit: int) -> str:
        text = str(output or "").strip()
        if len(text) <= limit:
            return text
        return text[-limit:]

    @staticmethod
    def _cleanup_request_dir(request_dir: Path | None, staging_root: Path | None) -> None:
        if request_dir is not None and request_dir.exists():
            shutil.rmtree(request_dir)
        if staging_root is not None:
            try:
                staging_root.rmdir()
            except FileNotFoundError:
                pass
            except OSError:
                # Another export request may still own the staging root.
                pass

    def _prepare_request(
        self, settings: ExportSubprocessSettings
    ) -> tuple[ExportJobRequest, Path, Path]:
        model_path = Path(self.model_path).expanduser().resolve(strict=True)
        if not model_path.is_file():
            raise FileNotFoundError(f"export model does not exist: {model_path}")
        staging_root = model_path.parent / settings.staging_dir_name
        staging_root.mkdir(parents=True, exist_ok=True)
        request_dir = staging_root / uuid4().hex
        request_dir.mkdir(parents=False, exist_ok=False)
        request = ExportJobRequest(
            model_path=model_path,
            request_dir=request_dir.resolve(),
            export_format=str(self.fmt or "").strip().lower(),
            imgsz=int(self.imgsz),
            half=bool(self.half),
            device=settings.device,
        )
        payload_path = request_dir / EXPORT_REQUEST_FILENAME
        payload_path.write_text(
            json.dumps(request.to_payload(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return request, payload_path, staging_root

    @staticmethod
    def _publish_protocol_result(
        request: ExportJobRequest,
        protocol_result: dict[str, Any],
    ) -> Path:
        staged_path = Path(str(protocol_result.get("staged_path") or ""))
        destination_name = str(
            protocol_result.get("destination_name") or ""
        ).strip()
        resolved_staged = staged_path.expanduser().resolve(strict=True)
        if not resolved_staged.is_relative_to(request.request_dir.resolve()):
            raise RuntimeError(
                f"export subprocess returned a path outside staging: {resolved_staged}"
            )
        if (
            not destination_name
            or Path(destination_name).name != destination_name
            or "/" in destination_name
            or "\\" in destination_name
        ):
            raise RuntimeError("export subprocess returned an invalid artifact name")
        if not valid_export_artifact(request.export_format, resolved_staged):
            raise RuntimeError(
                f"export subprocess returned an invalid artifact: {resolved_staged}"
            )

        destination = request.model_path.parent / destination_name
        if destination.resolve() == request.model_path.resolve():
            raise RuntimeError("export artifact must not replace the source model")
        published = publish_export_artifact(resolved_staged, destination)
        if not valid_export_artifact(request.export_format, published):
            raise RuntimeError(f"published export artifact is invalid: {published}")
        return published

    def run(self) -> None:
        request: ExportJobRequest | None = None
        request_dir: Path | None = None
        staging_root: Path | None = None
        protocol_result: dict[str, Any] = {}
        try:
            if self._stop_requested():
                self.cancelled.emit("")
                return

            config = GUIConfigManager()
            settings = ExportSubprocessSettings.from_config(config)
            request, payload_path, staging_root = self._prepare_request(settings)
            request_dir = request.request_dir
            project_root = Path(__file__).resolve().parents[3]
            protocol_error = ""

            def on_line(line: str) -> None:
                nonlocal protocol_error
                message = parse_export_protocol_line(line)
                if message is None:
                    logger.debug("[ExportProcess] %s", line)
                    return
                if message.kind == "progress":
                    value = message.payload.get("value")
                    text = message.payload.get("message")
                    if (
                        isinstance(value, int)
                        and not isinstance(value, bool)
                        and 0 <= value <= 100
                        and isinstance(text, str)
                    ):
                        self.progress_changed.emit(value, text)
                    return
                if message.kind == "result":
                    protocol_result.clear()
                    protocol_result.update(message.payload)
                    return
                if message.kind == "error":
                    protocol_error = str(message.payload.get("message") or "").strip()

            subprocess_settings = StreamingSubprocessSettings(
                poll_interval_seconds=settings.poll_interval_seconds,
                terminate_timeout_seconds=settings.terminate_timeout_seconds,
            )
            result = run_streaming_subprocess(
                self._build_subprocess_command(payload_path),
                cwd=str(request_dir),
                env=self._build_subprocess_environment(project_root),
                settings=subprocess_settings,
                on_line=on_line,
                stop_check=self._stop_requested,
                cancelled_message="model export cancelled",
            )
            if result.returncode != 0:
                detail = protocol_error or self._error_output(
                    result.output, settings.output_max_chars
                )
                raise RuntimeError(
                    f"export subprocess failed with exit code {result.returncode}"
                    + (f": {detail}" if detail else "")
                )
            if not protocol_result:
                raise RuntimeError("export subprocess exited without an artifact result")

            published = self._publish_protocol_result(request, protocol_result)

            if self._stop_requested():
                self.cancelled.emit(str(published))
                return
            self.progress_changed.emit(100, "导出完成")
            self.result_ready.emit(str(published))
        except StreamingSubprocessCancelled:
            if request is not None and protocol_result:
                try:
                    published = self._publish_protocol_result(
                        request,
                        protocol_result,
                    )
                except Exception as exc:
                    logger.error(
                        "completed export artifact could not be retained after cancellation: %s",
                        exc,
                        exc_info=True,
                    )
                    self.error_occurred.emit(str(exc))
                else:
                    self.cancelled.emit(str(published))
            else:
                self.cancelled.emit("")
        except Exception as exc:
            logger.error("export worker failed: %s", exc, exc_info=True)
            self.error_occurred.emit(str(exc))
        finally:
            try:
                self._cleanup_request_dir(request_dir, staging_root)
            except OSError as exc:
                logger.warning("unable to clean export staging directory: %s", exc)


__all__ = ["_ExportThread"]
