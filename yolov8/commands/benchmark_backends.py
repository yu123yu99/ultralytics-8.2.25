"""CLI command for read-only multi-backend acceptance benchmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from yolov8.commands.base import BaseCommand
from yolov8.optimization.backend_acceptance import (
    MultiBackendAcceptanceReport,
    MultiBackendAcceptanceRunner,
)
from yolov8.utils.auto_tuner_backends import normalize_backend
from yolov8.utils.config import get_config


def _config_directory(config: Any, requested_path: str) -> Path:
    resolved = getattr(config, "_config_file", requested_path)
    return Path(resolved).expanduser().resolve().parent


def _resolve_input_path(value: str, base_directory: Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base_directory / path).resolve()


def _parse_artifacts(
    values: list[str],
    base_directory: Path,
) -> dict[str, Path]:
    artifacts: dict[str, Path] = {}
    for value in values:
        backend, separator, raw_path = value.partition("=")
        if not separator or not backend.strip() or not raw_path.strip():
            raise ValueError(
                f"无效 --artifact 值 {value!r}，格式应为 BACKEND=PATH"
            )
        normalized = normalize_backend(backend)
        if normalized in artifacts:
            raise ValueError(f"重复指定后端产物: {normalized}")
        artifacts[normalized] = _resolve_input_path(raw_path.strip(), base_directory)
    return artifacts


def _render_report(report: MultiBackendAcceptanceReport) -> None:
    print(f"验收状态: {'PASS' if report.accepted else 'FAIL'}")
    print(f"参考后端: {report.reference_backend}")
    print(f"样本数量: {len(report.image_paths)}")
    print("")
    print("性能结果:")
    for result in report.performance:
        if result.error:
            print(f"- {result.backend}: ERROR - {result.error}")
            continue
        memory = (
            "-"
            if result.gpu_memory_delta_mb is None
            else f"{result.gpu_memory_delta_mb:.1f} MB"
        )
        print(
            f"- {result.backend} ({result.device}): "
            f"{result.throughput_fps:.2f} FPS, "
            f"mean={result.latency_ms_mean:.2f} ms, "
            f"P95={result.latency_ms_p95:.2f} ms, "
            f"GPUΔ={memory}"
        )
    print("")
    print("一致性结果:")
    for result in report.parity:
        print(
            f"- {result.backend}: {'PASS' if result.accepted else 'FAIL'}, "
            f"match={result.match_ratio:.4f}, "
            f"mean IoU={result.box_iou_mean:.4f}, "
            f"max conf Δ={result.confidence_delta_max:.4f}"
        )
        for issue in result.issues:
            print(f"  - {issue}")
    for issue in report.contract_issues:
        print(f"- 契约问题: {issue}")
    if report.fastest_backend:
        print(f"\n最快后端: {report.fastest_backend}")


class BenchmarkBackendsCommand(BaseCommand):
    """对现有模型产物执行多图一致性与性能验收，不训练也不导出。"""

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--config",
            default="config.yaml",
            help="统一配置文件路径",
        )
        parser.add_argument(
            "--artifact",
            action="append",
            required=True,
            metavar="BACKEND=PATH",
            help="现有后端产物；可重复指定",
        )
        parser.add_argument(
            "--image",
            action="append",
            required=True,
            metavar="PATH",
            help="验收图片或图片目录；可重复指定",
        )
        parser.add_argument(
            "--reference",
            default=None,
            help="覆盖配置中的参考后端",
        )
        parser.add_argument(
            "--json",
            action="store_true",
            help="输出 JSON 结果",
        )

    def execute(self, args: argparse.Namespace) -> int:
        config = get_config(args.config)
        base_directory = _config_directory(config, args.config)
        artifacts = _parse_artifacts(args.artifact, base_directory)
        image_inputs = [
            _resolve_input_path(value, base_directory) for value in args.image
        ]
        runner = MultiBackendAcceptanceRunner(config)
        report = runner.run(
            artifacts,
            image_inputs,
            reference_backend=args.reference,
        )
        if args.json:
            print(json.dumps(report.as_dict(), ensure_ascii=False, indent=2))
        else:
            _render_report(report)
        return 0 if report.accepted else 1


__all__ = ["BenchmarkBackendsCommand"]
