"""Command-line entry point for deployment model exports."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any, Callable, Sequence

from yolov8.deployment.deployer import UnifiedEdgeDeployer
from yolov8.utils.common.standardized_logger import get_logger
from yolov8.utils.config import get_config_manager


logger = get_logger("Exporter")
SUPPORTED_FORMATS = ("onnx", "engine", "tensorrt", "openvino", "all")
ALL_EXPORT_FORMATS = ("onnx", "tensorrt", "openvino")


def _positive_image_size(value: str) -> int:
    try:
        normalized = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("imgsz 必须是正整数") from exc
    if normalized <= 0:
        raise argparse.ArgumentTypeError("imgsz 必须是正整数")
    return normalized


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="YOLOv8 Model Export Tool")
    parser.add_argument("--model", required=True, help="待导出的模型文件")
    parser.add_argument(
        "--format",
        choices=SUPPORTED_FORMATS,
        help="导出格式；engine 与 tensorrt 等价",
    )
    parser.add_argument(
        "--imgsz",
        type=_positive_image_size,
        help="导出输入尺寸；未指定时使用全局配置",
    )
    parser.add_argument(
        "--half",
        action="store_true",
        default=None,
        help="启用 FP16 导出",
    )
    parser.add_argument("--output", help="导出产物目标目录")
    parser.add_argument("--config", help="可选的配置文件路径")
    return parser


def _config_get(config: Any, key: str, default: Any = None) -> Any:
    try:
        return config.get(key, default)
    except TypeError:
        return config.get(key, default=default)


def _config_bool(value: Any, key: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in {0, 1}:
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
    raise ValueError(f"{key} 必须是布尔值")


def _resolve_format(config: Any, requested: str | None) -> str:
    value = requested or _config_get(
        config,
        "deployment.export_cli.default_format",
        "onnx",
    )
    normalized = str(value or "").strip().lower()
    if normalized == "tensorrt":
        normalized = "engine"
    if normalized not in SUPPORTED_FORMATS:
        raise ValueError(
            "deployment.export_cli.default_format 配置无效: "
            f"{value!r}"
        )
    return normalized


def _apply_runtime_overrides(
    config: Any,
    *,
    export_format: str,
    image_size: int | None,
    half: bool | None,
    output_dir: Path | None,
) -> None:
    enabled_formats = {
        "onnx": export_format in {"onnx", "all"},
        "tensorrt": export_format in {"engine", "all"},
        "openvino": export_format in {"openvino", "all"},
    }
    for name, enabled in enabled_formats.items():
        config.set(f"deployment.optimization.{name}", enabled)
    if image_size is not None:
        config.set("optimization.imgsz", image_size)
    if half is not None:
        config.set("deployment.optimization.fp16", half)
        config.set("optimization.fp16", half)
        config.set("optimization.onnx_half", half)
    if output_dir is not None:
        config.set("paths.output", str(output_dir))


def _validated_model_path(value: str) -> Path:
    text = str(value or "").strip()
    if not text:
        raise ValueError("--model 不能为空")
    path = Path(text).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"模型文件不存在: {path}")
    return path


def _validated_output_directory(value: str | None) -> Path | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        raise ValueError("--output 不能为空")
    path = Path(text).expanduser().resolve()
    if path.exists() and not path.is_dir():
        raise NotADirectoryError(f"输出路径不是目录: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _copy_export_artifact(
    artifact_path: str | Path,
    output_dir: Path | None,
    *,
    overwrite: bool,
) -> Path:
    artifact = Path(artifact_path).expanduser().resolve()
    if not artifact.exists() or not (artifact.is_file() or artifact.is_dir()):
        raise FileNotFoundError(f"导出产物不存在: {artifact}")
    if artifact.is_file() and artifact.stat().st_size <= 0:
        raise OSError(f"导出产物为空文件: {artifact}")
    if artifact.is_dir() and not any(artifact.iterdir()):
        raise OSError(f"导出产物为空目录: {artifact}")
    if output_dir is None:
        return artifact

    destination = output_dir / artifact.name
    if destination.resolve() == artifact:
        return artifact
    if destination.exists():
        if not overwrite:
            raise FileExistsError(f"输出产物已存在: {destination}")
        if destination.is_dir():
            shutil.rmtree(destination)
        else:
            destination.unlink()
    if artifact.is_dir():
        shutil.copytree(artifact, destination)
    else:
        shutil.copy2(artifact, destination)
    if not destination.exists():
        raise OSError(f"复制导出产物失败: {destination}")
    return destination.resolve()


def _resolve_export_artifacts(
    deployer: Any,
    exported_path: str | Path,
    export_format: str,
) -> dict[str, str | Path]:
    if export_format != "all":
        return {export_format: exported_path}

    artifacts = getattr(deployer, "last_export_artifacts", None)
    if not isinstance(artifacts, dict):
        raise RuntimeError("部署器未提供多格式导出产物映射")
    missing = [
        name
        for name in ALL_EXPORT_FORMATS
        if not artifacts.get(name)
    ]
    if missing:
        raise RuntimeError(
            "多格式导出不完整，缺少: " + ", ".join(missing)
        )
    return {name: artifacts[name] for name in ALL_EXPORT_FORMATS}


def _deliver_export_artifacts(
    artifacts: dict[str, str | Path],
    output_dir: Path | None,
    *,
    overwrite: bool,
) -> dict[str, Path]:
    validated = {
        name: _copy_export_artifact(
            path,
            None,
            overwrite=overwrite,
        )
        for name, path in artifacts.items()
    }
    if output_dir is None:
        return validated

    destinations = {
        name: (output_dir / path.name).resolve()
        for name, path in validated.items()
    }
    if len(set(destinations.values())) != len(destinations):
        raise FileExistsError("多个导出产物具有相同的目标文件名")
    if not overwrite:
        collisions = [
            destination
            for name, destination in destinations.items()
            if destination != validated[name] and destination.exists()
        ]
        if collisions:
            raise FileExistsError(
                "输出产物已存在: "
                + ", ".join(str(path) for path in collisions)
            )

    return {
        name: _copy_export_artifact(
            path,
            output_dir,
            overwrite=overwrite,
        )
        for name, path in validated.items()
    }


def run_export(
    argv: Sequence[str] | None = None,
    *,
    config_manager: Any = None,
    deployer_factory: Callable[..., Any] = UnifiedEdgeDeployer,
) -> int:
    """Run an export and return a process-compatible exit code."""
    args = build_parser().parse_args(argv)
    try:
        model_path = _validated_model_path(args.model)
        output_dir = _validated_output_directory(args.output)
        config = (
            config_manager
            if config_manager is not None
            else get_config_manager(args.config)
        )
        export_format = _resolve_format(config, args.format)
        _apply_runtime_overrides(
            config,
            export_format=export_format,
            image_size=args.imgsz,
            half=args.half,
            output_dir=output_dir,
        )
        auto_detect_key = "deployment.export_cli.auto_detect"
        auto_detect = _config_bool(
            _config_get(
                config,
                auto_detect_key,
                True,
            ),
            auto_detect_key,
        )
        overwrite_key = "deployment.export_cli.overwrite_output"
        overwrite = _config_bool(
            _config_get(
                config,
                overwrite_key,
                False,
            ),
            overwrite_key,
        )

        logger.info("正在初始化部署器以导出模型: %s", model_path)
        deployer = deployer_factory(
            auto_detect=auto_detect,
            config_manager=config,
        )
        exported_path = deployer.optimize_model(model_path=str(model_path))
        artifacts = _resolve_export_artifacts(
            deployer,
            exported_path,
            export_format,
        )
        final_paths = _deliver_export_artifacts(
            artifacts,
            output_dir,
            overwrite=overwrite,
        )
        for name, final_path in final_paths.items():
            logger.info("%s 导出成功，产物路径: %s", name, final_path)
        return 0
    except Exception as exc:
        logger.error("导出失败: %s", exc, exc_info=True)
        return 1


def main(argv: Sequence[str] | None = None) -> int:
    return run_export(argv)


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ALL_EXPORT_FORMATS",
    "SUPPORTED_FORMATS",
    "build_parser",
    "main",
    "run_export",
]
