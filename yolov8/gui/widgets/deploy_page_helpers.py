#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DeployPage 的辅助线程。"""
from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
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
import yaml

from yolov8.config.config_utils import GUIConfigManager
from yolov8.utils.common.filesystem_retry import load_filesystem_retry_settings
from yolov8.utils.common.streaming_subprocess import (
    StreamingSubprocessCancelled,
    StreamingSubprocessSettings,
    run_streaming_subprocess,
)
from yolov8.utils.ops_field_upgrade_config import FieldUpgradeSettings
from yolov8.utils.ops_site_backup_config import SiteBackupSettings

from .deploy_runtime import (
    DeploymentJobRequest,
    DeploymentPublicationSettings,
    build_deployment_config_snapshot,
    deployment_artifact_size_bytes,
    publish_deployment_artifacts,
)
from .deploy_aux_runtime import (
    DeployAuxJobRequest,
    publish_field_package_result,
    publish_midas_export_result,
    publish_trt_tune_result,
)
from .deploy_aux_subprocess_protocol import (
    AUX_REQUEST_FILENAME,
    DeployAuxSubprocessSettings,
    parse_deploy_aux_protocol_line,
)
from .deploy_ops_runtime import (
    OPS_JOB_KINDS,
    publish_deploy_ops_result,
)
from .deploy_subprocess_protocol import (
    DEPLOY_REQUEST_FILENAME,
    DeploySubprocessSettings,
    parse_deploy_protocol_line,
)

logger = logging.getLogger(__name__)


class _DeployTaskCancelled(Exception):
    """Internal cooperative-cancellation marker for deployment workers."""


class _CancellableDeployThread(QThread):
    """QThread with a cancellation flag that also works before ``start()``."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._stop_event = threading.Event()

    def request_stop(self) -> None:
        self._stop_event.set()
        self.requestInterruption()

    def cancellation_requested(self) -> bool:
        return self._stop_event.is_set() or self.isInterruptionRequested()


def _raise_if_cancelled(thread: _CancellableDeployThread) -> None:
    if thread.cancellation_requested():
        raise _DeployTaskCancelled


class _DeployThread(_CancellableDeployThread):
    log_line = Signal(str)
    progress_update = Signal(int)
    finished_ok = Signal(str, float)
    verification_ready = Signal(object)
    cancelled = Signal(str)
    error_occurred = Signal(str)

    def __init__(
        self,
        model_path: str,
        platform: str,
        use_onnx: bool,
        use_trt: bool,
        use_fp16: bool,
        run_benchmark: bool,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._model_path = model_path
        self._platform = platform
        self._use_onnx = use_onnx
        self._use_trt = use_trt
        self._use_fp16 = use_fp16
        self._run_benchmark = run_benchmark

    def _build_subprocess_command(self, payload_path: Path) -> list[str]:
        return [
            sys.executable,
            "-u",
            "-m",
            "yolov8.gui.widgets.deploy_subprocess_entry",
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
    def _effective_config_data(config: Any) -> Mapping[str, Any]:
        data = getattr(config, "config_data", None)
        if isinstance(data, Mapping):
            return data
        loader = getattr(config, "load", None)
        if callable(loader):
            data = loader()
        if not isinstance(data, Mapping):
            raise TypeError("GUI configuration did not provide a mapping snapshot")
        return data

    def _resolve_model_path(self, config: GUIConfigManager) -> Path:
        candidate = str(self._model_path or "").strip()
        if not candidate:
            candidate = str(config.get_model_path() or "").strip()
        model_path = Path(candidate).expanduser().resolve(strict=True)
        if not model_path.is_file():
            raise FileNotFoundError(f"deployment model does not exist: {model_path}")
        return model_path

    def _prepare_request(
        self,
        config: GUIConfigManager,
        settings: DeploySubprocessSettings,
        publication: DeploymentPublicationSettings,
    ) -> tuple[DeploymentJobRequest, Path, Path]:
        model_path = self._resolve_model_path(config)
        staging_root = publication.destination_root / settings.staging_dir_name
        staging_root.mkdir(parents=True, exist_ok=True)
        request_dir = staging_root / uuid4().hex
        request_dir.mkdir(parents=False, exist_ok=False)
        try:
            config_path = request_dir / "deployment-config.yaml"
            snapshot = build_deployment_config_snapshot(
                self._effective_config_data(config),
                request_dir,
                publication,
                platform=self._platform,
                use_onnx=self._use_onnx,
                use_trt=self._use_trt,
                use_fp16=self._use_fp16,
            )
            config_path.write_text(
                yaml.safe_dump(snapshot, allow_unicode=True, sort_keys=False),
                encoding="utf-8",
            )
            request = DeploymentJobRequest(
                model_path=model_path,
                request_dir=request_dir.resolve(),
                config_path=config_path.resolve(),
                run_benchmark=bool(self._run_benchmark),
                validate_after_deploy=bool(
                    config.get("deployment.validate_after_deploy", False)
                ),
                package_name=publication.package_name,
                compress=publication.compress,
            )
            payload_path = request_dir / DEPLOY_REQUEST_FILENAME
            payload_path.write_text(
                json.dumps(request.to_payload(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            shutil.rmtree(request_dir, ignore_errors=True)
            try:
                staging_root.rmdir()
            except OSError:
                pass
            raise
        return request, payload_path, staging_root

    @staticmethod
    def _cleanup_request_dir(
        request_dir: Path | None,
        staging_root: Path | None,
    ) -> None:
        if request_dir is not None and request_dir.exists():
            shutil.rmtree(request_dir)
        if staging_root is not None:
            try:
                staging_root.rmdir()
            except (FileNotFoundError, OSError):
                pass

    @staticmethod
    def _error_output(output: str, limit: int) -> str:
        text = str(output or "").strip()
        return text if len(text) <= limit else text[-limit:]

    @staticmethod
    def _publish_protocol_result(
        request: DeploymentJobRequest,
        protocol_result: dict[str, Any],
        publication: DeploymentPublicationSettings,
    ) -> tuple[Path, float]:
        staged_dir = Path(str(protocol_result.get("staged_package_dir") or ""))
        archive_text = str(protocol_result.get("staged_archive_path") or "").strip()
        staged_archive = Path(archive_text) if archive_text else None
        resolved_dir = staged_dir.expanduser().resolve(strict=True)
        if not resolved_dir.is_relative_to(request.request_dir):
            raise RuntimeError("deployment subprocess returned a package outside staging")
        if staged_archive is not None:
            resolved_archive = staged_archive.expanduser().resolve(strict=True)
            if not resolved_archive.is_relative_to(request.request_dir):
                raise RuntimeError("deployment subprocess returned an archive outside staging")
        else:
            resolved_archive = None
        published = publish_deployment_artifacts(
            resolved_dir,
            resolved_archive,
            publication,
        )
        size_mb = deployment_artifact_size_bytes(published) / (1024 * 1024)
        return published, size_mb

    def run(self) -> None:
        request: DeploymentJobRequest | None = None
        request_dir: Path | None = None
        staging_root: Path | None = None
        publication: DeploymentPublicationSettings | None = None
        protocol_result: dict[str, Any] = {}
        try:
            _raise_if_cancelled(self)
            config = GUIConfigManager()
            settings = DeploySubprocessSettings.from_config(config)
            publication = DeploymentPublicationSettings.from_config(config)
            request, payload_path, staging_root = self._prepare_request(
                config,
                settings,
                publication,
            )
            request_dir = request.request_dir
            project_root = Path(__file__).resolve().parents[3]
            protocol_error = ""

            def on_line(line: str) -> None:
                nonlocal protocol_error
                message = parse_deploy_protocol_line(line)
                if message is None:
                    self.log_line.emit(line)
                    return
                if message.kind == "progress":
                    value = message.payload.get("value")
                    text = message.payload.get("message")
                    if isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 100:
                        self.progress_update.emit(value)
                    if isinstance(text, str) and text.strip():
                        self.log_line.emit(text)
                    return
                if message.kind == "verification":
                    self.verification_ready.emit(message.payload)
                    return
                if message.kind == "result":
                    protocol_result.clear()
                    protocol_result.update(message.payload)
                    return
                if message.kind == "error":
                    protocol_error = str(message.payload.get("message") or "").strip()

            result = run_streaming_subprocess(
                self._build_subprocess_command(payload_path),
                cwd=str(request_dir),
                env=self._build_subprocess_environment(project_root),
                settings=StreamingSubprocessSettings(
                    poll_interval_seconds=settings.poll_interval_seconds,
                    terminate_timeout_seconds=settings.terminate_timeout_seconds,
                ),
                on_line=on_line,
                stop_check=self.cancellation_requested,
                cancelled_message="deployment cancelled",
            )
            if result.returncode != 0:
                detail = protocol_error or self._error_output(
                    result.output,
                    settings.output_max_chars,
                )
                raise RuntimeError(
                    f"deployment subprocess failed with exit code {result.returncode}"
                    + (f": {detail}" if detail else "")
                )
            if not protocol_result:
                raise RuntimeError("deployment subprocess exited without a package result")

            published, size_mb = self._publish_protocol_result(
                request,
                protocol_result,
                publication,
            )
            if self.cancellation_requested():
                self.cancelled.emit(str(published))
                return
            self.progress_update.emit(100)
            self.finished_ok.emit(str(published), float(size_mb))
        except StreamingSubprocessCancelled:
            if request is not None and publication is not None and protocol_result:
                try:
                    published, _size_mb = self._publish_protocol_result(
                        request,
                        protocol_result,
                        publication,
                    )
                except Exception as exc:
                    logger.error(
                        "completed deployment could not be retained after cancellation: %s",
                        exc,
                        exc_info=True,
                    )
                    self.error_occurred.emit(str(exc))
                else:
                    self.cancelled.emit(str(published))
            else:
                self.cancelled.emit("")
        except _DeployTaskCancelled:
            self.cancelled.emit("")
        except Exception as exc:
            logger.error("Deploy thread failed: %s", exc, exc_info=True)
            self.error_occurred.emit(str(exc))
        finally:
            try:
                self._cleanup_request_dir(request_dir, staging_root)
            except OSError as exc:
                logger.warning("unable to clean deployment staging directory: %s", exc)


class _DeployAuxThread(_CancellableDeployThread):
    """Shared child-process lifecycle for deploy-page auxiliary jobs."""

    _job_kind = ""

    def _build_subprocess_command(self, payload_path: Path) -> list[str]:
        return [
            sys.executable,
            "-u",
            "-m",
            "yolov8.gui.widgets.deploy_aux_subprocess_entry",
            "--payload",
            str(payload_path),
        ]

    @staticmethod
    def _build_subprocess_environment(project_root: Path) -> dict[str, str]:
        return _DeployThread._build_subprocess_environment(project_root)

    @staticmethod
    def _resolve_config_path(value: Any, project_root: Path) -> Path:
        text = str(value or "").strip()
        if not text:
            raise KeyError("配置路径不能为空")
        path = Path(text).expanduser()
        if not path.is_absolute():
            path = project_root / path
        return path.resolve()

    def _prepare_aux_request(
        self,
        settings: DeployAuxSubprocessSettings,
        project_root: Path,
        staging_parent: Path,
        parameters: dict[str, Any],
    ) -> tuple[DeployAuxJobRequest, Path, Path]:
        staging_parent.mkdir(parents=True, exist_ok=True)
        staging_root = staging_parent / settings.staging_dir_name
        staging_root.mkdir(parents=True, exist_ok=True)
        request_dir = staging_root / uuid4().hex
        request_dir.mkdir(parents=False, exist_ok=False)
        request = DeployAuxJobRequest(
            kind=self._job_kind,
            request_dir=request_dir.resolve(),
            project_root=project_root.resolve(),
            parameters=parameters,
        )
        payload_path = request_dir / AUX_REQUEST_FILENAME
        try:
            payload_path.write_text(
                json.dumps(request.to_payload(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            shutil.rmtree(request_dir, ignore_errors=True)
            try:
                staging_root.rmdir()
            except OSError:
                pass
            raise
        return request, payload_path, staging_root

    @staticmethod
    def _cleanup_aux_request(request_dir: Path | None, staging_root: Path | None) -> None:
        _DeployThread._cleanup_request_dir(request_dir, staging_root)

    def _emit_aux_progress(self, value: int, message: str) -> None:
        del value, message

    def _emit_aux_log(self, line: str) -> None:
        del line

    def _run_and_publish(
        self,
        *,
        parameters: dict[str, Any],
        staging_parent: Path,
        publisher,
        config: Any,
    ) -> tuple[Any, bool]:
        _raise_if_cancelled(self)
        settings = DeployAuxSubprocessSettings.from_config(config)
        project_root = Path(__file__).resolve().parents[3]
        request: DeployAuxJobRequest | None = None
        request_dir: Path | None = None
        staging_root: Path | None = None
        protocol_result: dict[str, Any] = {}
        protocol_error = ""
        try:
            request, payload_path, staging_root = self._prepare_aux_request(
                settings,
                project_root,
                staging_parent,
                parameters,
            )
            request_dir = request.request_dir

            def on_line(line: str) -> None:
                nonlocal protocol_error
                message = parse_deploy_aux_protocol_line(line)
                if message is None:
                    logger.debug("[DeployAuxProcess] %s", line)
                    self._emit_aux_log(line)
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
                        self._emit_aux_progress(value, text)
                    return
                if message.kind == "result":
                    protocol_result.clear()
                    protocol_result.update(message.payload)
                    return
                if message.kind == "error":
                    protocol_error = str(
                        message.payload.get("message") or ""
                    ).strip()

            cancelled_after_result = False
            try:
                process_result = run_streaming_subprocess(
                    self._build_subprocess_command(payload_path),
                    cwd=str(request_dir),
                    env=self._build_subprocess_environment(project_root),
                    settings=StreamingSubprocessSettings(
                        poll_interval_seconds=settings.poll_interval_seconds,
                        terminate_timeout_seconds=settings.terminate_timeout_seconds,
                    ),
                    on_line=on_line,
                    stop_check=self.cancellation_requested,
                    cancelled_message=f"{self._job_kind} cancelled",
                )
            except StreamingSubprocessCancelled:
                if not protocol_result:
                    raise
                cancelled_after_result = True
            else:
                if process_result.returncode != 0:
                    detail = protocol_error or _DeployThread._error_output(
                        process_result.output,
                        settings.output_max_chars,
                    )
                    raise RuntimeError(
                        "deployment auxiliary subprocess failed with exit code "
                        f"{process_result.returncode}"
                        + (f": {detail}" if detail else "")
                    )
                if not protocol_result:
                    raise RuntimeError(
                        "deployment auxiliary subprocess exited without a result"
                    )

            published = publisher(
                request,
                protocol_result,
                load_filesystem_retry_settings(config),
            )
            return published, cancelled_after_result or self.cancellation_requested()
        finally:
            try:
                self._cleanup_aux_request(request_dir, staging_root)
            except OSError as exc:
                logger.warning(
                    "unable to clean deploy auxiliary staging directory: %s",
                    exc,
                )


class _TRTTuneThread(_DeployAuxThread):
    log_line = Signal(str)
    finished_ok = Signal(dict)
    cancelled = Signal()
    error_occurred = Signal(str)
    _job_kind = "trt_tune"

    def __init__(
        self,
        model_path: str,
        test_image: str,
        precisions: list[str],
        num_runs: int,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._model_path = model_path
        self._test_image = test_image
        self._precisions = precisions
        self._num_runs = num_runs

    def run(self) -> None:
        try:
            _raise_if_cancelled(self)
            self.log_line.emit("[TRT 调优] 正在初始化调优器...")
            config = GUIConfigManager()
            model_path = Path(self._model_path).expanduser().resolve(strict=True)
            test_image = Path(self._test_image).expanduser().resolve(strict=True)
            workspace_sizes = config.get(
                "deployment.tensorrt_tuning.workspace_sizes_gb", None
            )
            if not isinstance(workspace_sizes, list):
                raise ValueError("TensorRT workspace_sizes_gb 配置必须是列表")
            best, cancelled = self._run_and_publish(
                parameters={
                    "model_path": str(model_path),
                    "test_image": str(test_image),
                    "precisions": list(self._precisions),
                    "num_runs": int(self._num_runs),
                    "workspace_sizes_gb": workspace_sizes,
                    "warmup_runs": config.get(
                        "deployment.tensorrt_tuning.warmup_runs", None
                    ),
                },
                staging_parent=model_path.parent,
                publisher=publish_trt_tune_result,
                config=config,
            )
            if cancelled:
                self.log_line.emit(
                    f"[TRT 调优] 已完成并保留最佳引擎: {best.get('engine_path', '')}"
                )
                self.cancelled.emit()
                return
            self.log_line.emit(
                f"[TRT 调优] 最佳配置: {best['precision']} -> "
                f"{best.get('fps', 0):.1f} FPS, "
                f"延迟 {best.get('avg_latency_ms', 0):.2f} ms"
            )
            self.finished_ok.emit(best)
        except StreamingSubprocessCancelled:
            self.cancelled.emit()
        except _DeployTaskCancelled:
            self.cancelled.emit()
        except Exception as exc:
            logger.error("TensorRT tune thread failed: %s", exc, exc_info=True)
            self.error_occurred.emit(str(exc))

    def _emit_aux_progress(self, value: int, message: str) -> None:
        self.log_line.emit(f"[TRT 调优] [{value}%] {message}")


class _MidasExportThread(_DeployAuxThread):
    log_line = Signal(str)
    finished_ok = Signal()
    cancelled = Signal()
    error_occurred = Signal(str)
    progress_update = Signal(int)
    _job_kind = "midas_export"

    def run(self) -> None:
        try:
            _raise_if_cancelled(self)
            config = GUIConfigManager()
            project_root = Path(__file__).resolve().parents[3]
            destination_dir = self._resolve_config_path(
                config.get("vision.depth.export.export_dir", None), project_root
            )
            input_size = config.get("vision.depth.export.input_size", None)
            if not isinstance(input_size, list):
                raise ValueError("MiDaS input_size 配置必须是列表")
            published, cancelled = self._run_and_publish(
                parameters={
                    "repository": config.get(
                        "vision.depth.export.repository", None
                    ),
                    "hub_model": config.get("vision.depth.export.hub_model", None),
                    "model_name": config.get("vision.depth.export.model_name", None),
                    "input_size": input_size,
                    "opset": config.get("vision.depth.export.opset", None),
                    "fp16": config.get("vision.depth.export.fp16", None),
                    "workspace_gb": config.get(
                        "vision.depth.export.workspace_gb", None
                    ),
                    "destination_dir": str(destination_dir),
                },
                staging_parent=destination_dir,
                publisher=publish_midas_export_result,
                config=config,
            )
            onnx_path, engine_path = published
            if engine_path is not None:
                self._emit_aux_progress(100, f"TensorRT 导出完成: {engine_path.name}")
            else:
                self._emit_aux_progress(
                    100,
                    f"ONNX 导出完成，将使用 ONNX Runtime: {onnx_path.name}",
                )
            if cancelled:
                self.cancelled.emit()
                return
            self.finished_ok.emit()
        except StreamingSubprocessCancelled:
            self.cancelled.emit()
        except _DeployTaskCancelled:
            self.cancelled.emit()
        except Exception as exc:
            logger.error("MiDaS export thread failed: %s", exc, exc_info=True)
            self.error_occurred.emit(str(exc))

    def _emit_aux_progress(self, value: int, message: str) -> None:
        self.log_line.emit(f"[MiDaS 导出] {message}")
        self.progress_update.emit(value)


class _FieldPackageThread(_DeployAuxThread):
    log_line = Signal(str)
    finished_ok = Signal(object)
    cancelled = Signal()
    error_occurred = Signal(str)
    progress_update = Signal(int)
    _job_kind = "field_package"

    def __init__(self, model_path: str, parent=None) -> None:
        super().__init__(parent)
        self._model_path = model_path

    def run(self) -> None:
        try:
            _raise_if_cancelled(self)
            self.log_line.emit("正在生成现场交付包：复制模型、配置、自检报告和启动脚本...")
            config = GUIConfigManager()
            project_root = Path(__file__).resolve().parents[3]
            model_path = Path(self._model_path).expanduser().resolve(strict=True)
            raw_config_path = getattr(config, "config_path", None)
            config_path = (
                Path(raw_config_path).expanduser().resolve()
                if raw_config_path
                else project_root / "config.yaml"
            )
            package_name = "现场交付包_" + datetime.now().strftime(
                "%Y%m%d_%H%M%S_%f"
            )
            destination_root = self._resolve_config_path(
                config.get("deployment.field_package.output_dir", None),
                project_root,
            )
            package, cancelled = self._run_and_publish(
                parameters={
                    "model_path": str(model_path),
                    "config_path": str(config_path) if config_path.is_file() else "",
                    "package_name": package_name,
                    "destination_root": str(destination_root),
                    "include_health": config.get(
                        "deployment.field_package.include_health", None
                    ),
                    "compress": config.get(
                        "deployment.field_package.compress", None
                    ),
                },
                staging_parent=destination_root,
                publisher=publish_field_package_result,
                config=config,
            )
            self.log_line.emit(f"现场交付包目录: {package.package_dir}")
            if package.zip_path:
                self.log_line.emit(f"现场交付包压缩文件: {package.zip_path}")
            if cancelled:
                self.cancelled.emit()
                return
            self.finished_ok.emit(package)
        except StreamingSubprocessCancelled:
            self.cancelled.emit()
        except _DeployTaskCancelled:
            self.cancelled.emit()
        except Exception as exc:
            logger.error("Field package thread failed: %s", exc, exc_info=True)
            self.error_occurred.emit(str(exc))

    def _emit_aux_progress(self, value: int, message: str) -> None:
        self.log_line.emit(message)
        self.progress_update.emit(value)


class _DeployOpsThread(_DeployAuxThread):
    """Cancellable child-process worker for deploy-page site operations."""

    log_line = Signal(str)
    progress_update = Signal(int, str)
    finished_ok = Signal(str, object)
    cancelled = Signal(str, object)
    error_occurred = Signal(str, str)

    def __init__(
        self,
        kind: str,
        parameters: dict[str, Any],
        parent=None,
    ) -> None:
        super().__init__(parent)
        if kind not in OPS_JOB_KINDS:
            raise ValueError(f"unsupported deploy operation job: {kind}")
        self._job_kind = kind
        self._parameters = dict(parameters)

    def run(self) -> None:
        try:
            _raise_if_cancelled(self)
            config = GUIConfigManager()
            project_root = Path(__file__).resolve().parents[3]
            if self._job_kind == "upgrade_assistant":
                staging_parent = FieldUpgradeSettings.from_config(
                    project_root,
                    config,
                ).report_dir
            else:
                staging_parent = SiteBackupSettings.from_config(
                    project_root,
                    config,
                ).backup_root
            published, cancelled = self._run_and_publish(
                parameters=self._parameters,
                staging_parent=staging_parent,
                publisher=publish_deploy_ops_result,
                config=config,
            )
            if cancelled:
                self.cancelled.emit(self._job_kind, published)
                return
            self.finished_ok.emit(self._job_kind, published)
        except StreamingSubprocessCancelled:
            self.cancelled.emit(self._job_kind, None)
        except _DeployTaskCancelled:
            self.cancelled.emit(self._job_kind, None)
        except Exception as exc:
            logger.error(
                "Deploy operation %s failed: %s",
                self._job_kind,
                exc,
                exc_info=True,
            )
            self.error_occurred.emit(self._job_kind, str(exc))

    def _emit_aux_progress(self, value: int, message: str) -> None:
        self.progress_update.emit(value, message)

    def _emit_aux_log(self, line: str) -> None:
        self.log_line.emit(line)


__all__ = [
    "_DeployOpsThread",
    "_DeployThread",
    "_FieldPackageThread",
    "_MidasExportThread",
    "_TRTTuneThread",
]
