"""Isolated execution and transactional publication for deploy helper jobs."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import shutil
from typing import Any, Callable, Mapping
import zipfile

from yolov8.utils.common.artifact_bundle_transaction import (
    ArtifactBundleItem,
    ArtifactBundleTransaction,
)
from yolov8.utils.common.filesystem_retry import FilesystemRetrySettings
from yolov8.utils.ops_feature_hub_records_core import FieldDeliveryPackage

from .deploy_aux_subprocess_protocol import (
    AUX_JOB_KINDS,
    AUX_PROTOCOL_SCHEMA_VERSION,
)


_TRT_PRECISIONS = frozenset({"fp32", "fp16", "int8"})


def _simple_name(value: Any, field_name: str) -> str:
    name = str(value or "").strip()
    if (
        not name
        or name in {".", ".."}
        or Path(name).name != name
        or "/" in name
        or "\\" in name
    ):
        raise ValueError(f"{field_name} must be one simple name")
    return name


def _positive_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a positive integer")
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a positive integer") from exc
    if number <= 0:
        raise ValueError(f"{field_name} must be a positive integer")
    return number


def _nonnegative_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a non-negative integer")
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a non-negative integer") from exc
    if number < 0:
        raise ValueError(f"{field_name} must be a non-negative integer")
    return number


def _positive_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be positive")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be positive") from exc
    if number <= 0:
        raise ValueError(f"{field_name} must be positive")
    return number


def _existing_file(value: Any, field_name: str) -> Path:
    path = Path(str(value or "")).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{field_name} does not exist: {path}")
    return path


def _inside_request(value: Any, request_dir: Path, field_name: str) -> Path:
    path = Path(str(value or "")).expanduser().resolve(strict=True)
    if not path.is_relative_to(request_dir.resolve()):
        raise RuntimeError(f"{field_name} escaped auxiliary staging: {path}")
    return path


def _valid_nonempty_file(path: Path, suffix: str) -> bool:
    return path.is_file() and path.stat().st_size > 0 and path.name.lower().endswith(suffix)


def _valid_field_package(package_dir: Path) -> bool:
    required = (
        package_dir / "模型",
        package_dir / "配置",
        package_dir / "文档",
        package_dir / "脚本",
        package_dir / "manifest.json",
        package_dir / "README_现场交付.md",
    )
    return package_dir.is_dir() and all(path.exists() for path in required)


def _valid_zip(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size <= 0:
        return False
    try:
        with zipfile.ZipFile(path) as archive:
            return bool(archive.namelist()) and archive.testzip() is None
    except (OSError, zipfile.BadZipFile):
        return False


@dataclass(frozen=True, slots=True)
class DeployAuxJobRequest:
    kind: str
    request_dir: Path
    project_root: Path
    parameters: dict[str, Any]

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "DeployAuxJobRequest":
        if payload.get("schema_version") != AUX_PROTOCOL_SCHEMA_VERSION:
            raise ValueError("unsupported deploy auxiliary request schema version")
        kind = str(payload.get("kind") or "").strip()
        if kind not in AUX_JOB_KINDS:
            raise ValueError(f"unsupported deploy auxiliary job: {kind}")
        request_dir = Path(str(payload.get("request_dir") or "")).expanduser().resolve()
        project_root = Path(str(payload.get("project_root") or "")).expanduser().resolve()
        parameters = payload.get("parameters")
        if not request_dir.is_dir():
            raise FileNotFoundError(f"auxiliary request directory does not exist: {request_dir}")
        if not project_root.is_dir():
            raise FileNotFoundError(f"project root does not exist: {project_root}")
        if not isinstance(parameters, dict):
            raise ValueError("deploy auxiliary parameters must be an object")
        return cls(kind, request_dir, project_root, dict(parameters))

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": AUX_PROTOCOL_SCHEMA_VERSION,
            "kind": self.kind,
            "request_dir": str(self.request_dir),
            "project_root": str(self.project_root),
            "parameters": self.parameters,
        }


def execute_trt_tune(
    request: DeployAuxJobRequest,
    *,
    progress: Callable[[int, str], None],
    tuner_factory: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    params = request.parameters
    model_path = _existing_file(params.get("model_path"), "TensorRT model")
    test_image = _existing_file(params.get("test_image"), "TensorRT test image")
    raw_precisions = params.get("precisions")
    if not isinstance(raw_precisions, list) or not raw_precisions:
        raise ValueError("TensorRT precisions must be a non-empty list")
    precisions = tuple(str(value).strip().lower() for value in raw_precisions)
    if any(value not in _TRT_PRECISIONS for value in precisions):
        raise ValueError("TensorRT precisions contain an unsupported value")
    if len(set(precisions)) != len(precisions):
        raise ValueError("TensorRT precisions must be unique")
    num_runs = _positive_int(params.get("num_runs"), "TensorRT num_runs")
    warmup_runs = _nonnegative_int(
        params.get("warmup_runs"), "TensorRT warmup_runs"
    )
    raw_workspaces = params.get("workspace_sizes_gb")
    if not isinstance(raw_workspaces, list) or not raw_workspaces:
        raise ValueError("TensorRT workspace_sizes_gb must be a non-empty list")
    workspaces = tuple(
        _positive_int(value, "TensorRT workspace size") for value in raw_workspaces
    )

    source_dir = request.request_dir / "source"
    source_dir.mkdir(parents=True, exist_ok=False)
    staged_model = source_dir / model_path.name
    staged_image = source_dir / test_image.name
    shutil.copy2(model_path, staged_model)
    if test_image.resolve() == model_path.resolve():
        staged_image = staged_model
    else:
        shutil.copy2(test_image, staged_image)

    if tuner_factory is None:
        from yolov8.core.tensorrt_tuner import TensorRTTuner

        tuner_factory = TensorRTTuner
    progress(10, "正在初始化 TensorRT 调优器...")
    tuner = tuner_factory(str(staged_model))
    best = tuner.auto_tune(
        test_image=str(staged_image),
        precisions=precisions,
        workspace_sizes=workspaces,
        num_runs=num_runs,
        warmup_runs=warmup_runs,
    )
    if not isinstance(best, dict):
        failures = [
            str(item.get("error") or "unknown failure")
            for item in getattr(tuner, "failed_results", [])
            if isinstance(item, dict)
        ]
        detail = "; ".join(failures[-3:])
        raise RuntimeError(
            "未生成有效的 TensorRT 配置，请检查 CUDA、TensorRT 和测试图片"
            + (f": {detail}" if detail else "")
        )

    staged_engine = Path(str(best.get("engine_path") or ""))
    if not staged_engine.is_absolute():
        staged_engine = source_dir / staged_engine
    staged_engine = _inside_request(staged_engine, request.request_dir, "TensorRT engine")
    if not _valid_nonempty_file(staged_engine, ".engine"):
        raise RuntimeError(f"TensorRT 调优未生成有效 engine: {staged_engine}")

    artifacts_dir = request.request_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=False)
    recommendations_path = artifacts_dir / "tensorrt_recommendations.json"
    recommendation_payload = {
        "model": str(model_path),
        "best_config": best,
        "all_results": list(getattr(tuner, "results", [])),
    }
    recommendations_path.write_text(
        json.dumps(recommendation_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    precision = _simple_name(best.get("precision"), "best TensorRT precision")
    progress(95, "TensorRT 调优完成，等待发布最佳引擎...")
    return {
        "best": best,
        "staged_engine": str(staged_engine),
        "engine_destination_name": f"{model_path.stem}.{precision}.engine",
        "staged_recommendations": str(recommendations_path),
        "recommendations_destination_name": (
            f"{model_path.stem}.tensorrt_recommendations.json"
        ),
    }


def execute_midas_export(
    request: DeployAuxJobRequest,
    *,
    progress: Callable[[int, str], None],
    model_loader: Callable[..., Any] | None = None,
    exporter_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    params = request.parameters
    repository = str(params.get("repository") or "").strip()
    hub_model = str(params.get("hub_model") or "").strip()
    model_name = _simple_name(params.get("model_name"), "MiDaS model_name")
    raw_input_size = params.get("input_size")
    if not repository or not hub_model:
        raise ValueError("MiDaS repository and hub_model must not be empty")
    if not isinstance(raw_input_size, list) or len(raw_input_size) != 2:
        raise ValueError("MiDaS input_size must contain two values")
    input_size = tuple(
        _positive_int(value, "MiDaS input size") for value in raw_input_size
    )
    opset = _positive_int(params.get("opset"), "MiDaS opset")
    fp16 = params.get("fp16")
    if not isinstance(fp16, bool):
        raise ValueError("MiDaS fp16 must be a boolean")
    workspace_gb = _positive_float(params.get("workspace_gb"), "MiDaS workspace_gb")

    if exporter_factory is None:
        from yolov8.vision.depth_learning.depth_exporter import DepthModelExporter

        exporter_factory = DepthModelExporter
    if model_loader is None:
        import torch

        model_loader = torch.hub.load

    def exporter_progress(message: str, value: int) -> None:
        progress(int(value), str(message))

    artifacts_dir = request.request_dir / "artifacts"
    exporter = exporter_factory(
        export_dir=str(artifacts_dir), progress_cb=exporter_progress
    )
    progress(5, "正在加载 MiDaS PyTorch 权重...")
    model = model_loader(
        repository,
        hub_model,
        pretrained=True,
        trust_repo=True,
    ).cpu().eval()
    progress(20, "正在导出 MiDaS ONNX...")
    onnx_path = exporter.export_onnx(
        model,
        input_size=input_size,
        model_name=model_name,
        opset=opset,
    )
    onnx_path = _inside_request(onnx_path, request.request_dir, "MiDaS ONNX")
    if not _valid_nonempty_file(onnx_path, ".onnx"):
        raise RuntimeError(f"MiDaS 未生成有效 ONNX: {onnx_path}")
    progress(65, "正在尝试构建 MiDaS TensorRT engine...")
    engine_path = exporter.export_tensorrt(
        onnx_path, fp16=fp16, workspace_gb=workspace_gb
    )
    staged_engine = ""
    if engine_path is not None:
        resolved_engine = _inside_request(
            engine_path, request.request_dir, "MiDaS TensorRT engine"
        )
        if not _valid_nonempty_file(resolved_engine, ".engine"):
            raise RuntimeError(f"MiDaS 未生成有效 TensorRT engine: {resolved_engine}")
        staged_engine = str(resolved_engine)
    progress(95, "MiDaS 产物已完成，等待发布...")
    return {
        "staged_onnx": str(onnx_path),
        "staged_engine": staged_engine,
        "onnx_destination_name": f"{model_name}.onnx",
        "engine_destination_name": f"{model_name}.engine",
    }


def execute_field_package(
    request: DeployAuxJobRequest,
    *,
    progress: Callable[[int, str], None],
    package_factory: Callable[..., FieldDeliveryPackage] | None = None,
) -> dict[str, Any]:
    params = request.parameters
    model_path = _existing_file(params.get("model_path"), "field package model")
    config_path_value = params.get("config_path")
    config_path = (
        _existing_file(config_path_value, "field package config")
        if config_path_value
        else None
    )
    package_name = _simple_name(params.get("package_name"), "field package_name")
    include_health = params.get("include_health")
    compress = params.get("compress")
    if not isinstance(include_health, bool) or not isinstance(compress, bool):
        raise ValueError("field package flags must be booleans")
    if package_factory is None:
        from yolov8.governance.ops_governance_field_delivery import (
            create_field_delivery_package,
        )

        package_factory = create_field_delivery_package

    output_root = request.request_dir / "artifacts"
    progress(10, "正在复制模型、配置和现场自检资料...")
    package = package_factory(
        model_path,
        config_path=config_path,
        project_root=request.project_root,
        output_root=output_root,
        package_name=package_name,
        include_health=include_health,
        compress=compress,
    )
    package_dir = _inside_request(
        package.package_dir, request.request_dir, "field package directory"
    )
    if package_dir.name != package_name or not _valid_field_package(package_dir):
        raise RuntimeError(f"现场交付包目录无效: {package_dir}")
    zip_path = ""
    if compress:
        resolved_zip = _inside_request(
            package.zip_path, request.request_dir, "field package archive"
        )
        if not _valid_zip(resolved_zip):
            raise RuntimeError(f"现场交付包 ZIP 无效: {resolved_zip}")
        zip_path = str(resolved_zip)
    progress(95, "现场交付包已完成，等待发布...")
    return {
        "package_name": package_name,
        "staged_package_dir": str(package_dir),
        "staged_zip_path": zip_path,
    }


def execute_deploy_aux_job(
    request: DeployAuxJobRequest,
    *,
    progress: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    notify = progress or (lambda _value, _message: None)
    if request.kind == "trt_tune":
        return execute_trt_tune(request, progress=notify)
    if request.kind == "midas_export":
        return execute_midas_export(request, progress=notify)
    if request.kind == "field_package":
        return execute_field_package(request, progress=notify)
    raise ValueError(f"unsupported deploy auxiliary job: {request.kind}")


def publish_trt_tune_result(
    request: DeployAuxJobRequest,
    result: Mapping[str, Any],
    retry_settings: FilesystemRetrySettings,
) -> dict[str, Any]:
    model_path = _existing_file(request.parameters.get("model_path"), "TensorRT model")
    staged_engine = _inside_request(
        result.get("staged_engine"), request.request_dir, "TensorRT engine"
    )
    staged_recommendations = _inside_request(
        result.get("staged_recommendations"),
        request.request_dir,
        "TensorRT recommendations",
    )
    engine_name = _simple_name(
        result.get("engine_destination_name"), "TensorRT engine destination"
    )
    recommendations_name = _simple_name(
        result.get("recommendations_destination_name"),
        "TensorRT recommendations destination",
    )
    best = result.get("best")
    if not isinstance(best, dict):
        raise RuntimeError("TensorRT subprocess returned an invalid best configuration")
    precision = _simple_name(best.get("precision"), "best TensorRT precision")
    expected_engine_name = f"{model_path.stem}.{precision}.engine"
    expected_recommendations_name = f"{model_path.stem}.tensorrt_recommendations.json"
    if (
        engine_name != expected_engine_name
        or recommendations_name != expected_recommendations_name
    ):
        raise RuntimeError("TensorRT subprocess returned unexpected destination names")
    engine_target = model_path.parent / engine_name
    recommendations_target = model_path.parent / recommendations_name

    recommendation_payload = json.loads(
        staged_recommendations.read_text(encoding="utf-8")
    )
    if not isinstance(recommendation_payload, dict):
        raise RuntimeError("TensorRT recommendations payload must be an object")
    published_engine_text = str(engine_target.resolve())
    published_best = dict(best)
    published_best["engine_path"] = published_engine_text
    recommendation_payload["best_config"] = published_best
    raw_results = recommendation_payload.get("all_results")
    if isinstance(raw_results, list):
        normalized_results = []
        for raw_result in raw_results:
            if not isinstance(raw_result, dict):
                continue
            item = dict(raw_result)
            is_best = (
                item.get("precision") == best.get("precision")
                and item.get("workspace_gb") == best.get("workspace_gb")
            )
            item["retained"] = is_best
            if is_best:
                item["engine_path"] = published_engine_text
            else:
                item.pop("engine_path", None)
            normalized_results.append(item)
        recommendation_payload["all_results"] = normalized_results
    staged_recommendations.write_text(
        json.dumps(recommendation_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    def validate() -> None:
        if not _valid_nonempty_file(engine_target, ".engine"):
            raise RuntimeError("published TensorRT engine is invalid")
        payload = json.loads(recommendations_target.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not isinstance(payload.get("best_config"), dict):
            raise RuntimeError("published TensorRT recommendations are invalid")

    ArtifactBundleTransaction(retry_settings).commit(
        [
            ArtifactBundleItem(staged_engine, engine_target),
            ArtifactBundleItem(staged_recommendations, recommendations_target),
        ],
        validate=validate,
    )
    published = published_best
    published["recommendations_path"] = str(recommendations_target.resolve())
    return published


def publish_midas_export_result(
    request: DeployAuxJobRequest,
    result: Mapping[str, Any],
    retry_settings: FilesystemRetrySettings,
) -> tuple[Path, Path | None]:
    destination_dir = Path(
        str(request.parameters.get("destination_dir") or "")
    ).expanduser().resolve()
    destination_dir.mkdir(parents=True, exist_ok=True)
    staged_onnx = _inside_request(
        result.get("staged_onnx"), request.request_dir, "MiDaS ONNX"
    )
    raw_engine = str(result.get("staged_engine") or "").strip()
    staged_engine = (
        _inside_request(raw_engine, request.request_dir, "MiDaS engine")
        if raw_engine
        else None
    )
    onnx_target = destination_dir / _simple_name(
        result.get("onnx_destination_name"), "MiDaS ONNX destination"
    )
    engine_target = destination_dir / _simple_name(
        result.get("engine_destination_name"), "MiDaS engine destination"
    )
    model_name = _simple_name(
        request.parameters.get("model_name"), "MiDaS model_name"
    )
    if (
        onnx_target.name != f"{model_name}.onnx"
        or engine_target.name != f"{model_name}.engine"
    ):
        raise RuntimeError("MiDaS subprocess returned unexpected destination names")

    def validate() -> None:
        if not _valid_nonempty_file(onnx_target, ".onnx"):
            raise RuntimeError("published MiDaS ONNX is invalid")
        if staged_engine is not None and not _valid_nonempty_file(engine_target, ".engine"):
            raise RuntimeError("published MiDaS TensorRT engine is invalid")
        if staged_engine is None and engine_target.exists():
            raise RuntimeError("stale MiDaS TensorRT engine was not removed")

    ArtifactBundleTransaction(retry_settings).commit(
        [
            ArtifactBundleItem(staged_onnx, onnx_target),
            ArtifactBundleItem(staged_engine, engine_target),
        ],
        validate=validate,
    )
    return onnx_target.resolve(), engine_target.resolve() if staged_engine else None


def publish_field_package_result(
    request: DeployAuxJobRequest,
    result: Mapping[str, Any],
    retry_settings: FilesystemRetrySettings,
) -> FieldDeliveryPackage:
    package_name = _simple_name(result.get("package_name"), "field package_name")
    expected_package_name = _simple_name(
        request.parameters.get("package_name"), "requested field package_name"
    )
    if package_name != expected_package_name:
        raise RuntimeError("field package subprocess returned an unexpected package name")
    staged_dir = _inside_request(
        result.get("staged_package_dir"), request.request_dir, "field package directory"
    )
    raw_zip = str(result.get("staged_zip_path") or "").strip()
    staged_zip = (
        _inside_request(raw_zip, request.request_dir, "field package archive")
        if raw_zip
        else None
    )
    destination_root_text = str(
        request.parameters.get("destination_root") or ""
    ).strip()
    if not destination_root_text:
        raise ValueError("field package destination_root must not be empty")
    destination_root = Path(destination_root_text).expanduser().resolve()
    destination_root.mkdir(parents=True, exist_ok=True)
    package_target = destination_root / package_name
    zip_target = destination_root / f"{package_name}.zip"

    def validate() -> None:
        if not _valid_field_package(package_target):
            raise RuntimeError("published field package is invalid")
        if staged_zip is not None and not _valid_zip(zip_target):
            raise RuntimeError("published field package archive is invalid")
        if staged_zip is None and zip_target.exists():
            raise RuntimeError("stale field package archive was not removed")

    ArtifactBundleTransaction(retry_settings).commit(
        [
            ArtifactBundleItem(staged_dir, package_target),
            ArtifactBundleItem(staged_zip, zip_target),
        ],
        validate=validate,
    )
    return FieldDeliveryPackage(
        package_dir=str(package_target.resolve()),
        zip_path=str(zip_target.resolve()) if staged_zip else "",
        manifest_path=str((package_target / "manifest.json").resolve()),
        readme_path=str((package_target / "README_现场交付.md").resolve()),
        health_report_path=str((package_target / "文档" / "实机自检报告.md").resolve()),
    )


__all__ = [
    "DeployAuxJobRequest",
    "execute_deploy_aux_job",
    "execute_field_package",
    "execute_midas_export",
    "execute_trt_tune",
    "publish_field_package_result",
    "publish_midas_export_result",
    "publish_trt_tune_result",
]
