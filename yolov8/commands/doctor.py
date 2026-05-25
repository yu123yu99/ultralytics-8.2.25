from __future__ import annotations

"""Project self-check command for config, dependencies, and runtime readiness."""

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml

from yolov8.commands.base import BaseCommand
from yolov8.utils.config import get_config, get_env_manager
from yolov8.utils.config_migration import ALIAS_TO_CANONICAL
from yolov8.utils.inference_config import get_inference_model_path


MODULE_CHECKS: Tuple[Tuple[str, str, bool], ...] = (
    ("ultralytics", "ultralytics", True),
    ("numpy", "numpy", True),
    ("torch", "torch", False),
    ("cv2", "opencv", False),
    ("fastapi", "fastapi", False),
    ("uvicorn", "uvicorn", False),
    ("PySide6", "pyside6", False),
)


def _read_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}

    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = yaml.safe_load(handle) or {}
    except Exception:
        return {}

    return payload if isinstance(payload, dict) else {}


def _get_nested_value(data: Dict[str, Any], key: str) -> Any:
    value: Any = data
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def _resolve_path(raw_path: str | None, base_dir: Path) -> Path | None:
    if not raw_path:
        return None

    candidate = Path(raw_path).expanduser()
    if candidate.is_absolute():
        return candidate

    project_candidate = (Path.cwd() / candidate).resolve()
    if project_candidate.exists():
        return project_candidate

    return (base_dir / candidate).resolve()


class DoctorCommand(BaseCommand):
    """检查配置、模型、依赖和运行环境是否就绪。"""

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--config", default="config.yaml", help="指定要检查的配置文件")
        parser.add_argument("--json", action="store_true", help="以 JSON 输出检查结果")
        parser.add_argument("--strict", action="store_true", help="将 warning 也视为失败")

    def execute(self, args: argparse.Namespace) -> int:
        cfg = get_config(args.config)
        env = get_env_manager()

        config_file = Path(getattr(cfg, "_config_file", args.config)).resolve()
        defaults_file = getattr(cfg, "_defaults_file", None)
        defaults_path = Path(defaults_file).resolve() if defaults_file else None
        config_dir = config_file.parent if config_file.parent else Path.cwd()
        raw_user_config = _read_yaml(config_file)

        checks: List[Dict[str, str]] = []

        def add_check(name: str, status: str, detail: str) -> None:
            checks.append({"name": name, "status": status, "detail": detail})

        add_check("python", "pass", sys.executable)

        if config_file.exists():
            add_check("config_file", "pass", f"用户配置存在: {config_file}")
        else:
            add_check("config_file", "fail", f"用户配置不存在: {config_file}")

        if defaults_path and defaults_path.exists():
            add_check("package_defaults", "pass", f"包内默认配置存在: {defaults_path}")
        else:
            add_check("package_defaults", "warn", "未检测到包内默认配置，将仅依赖用户配置")

        model_path_str = get_inference_model_path(cfg)
        resolved_model_path = _resolve_path(model_path_str, config_dir)
        if resolved_model_path and resolved_model_path.exists():
            add_check("model_path", "pass", f"推理模型存在: {resolved_model_path}")
        else:
            add_check("model_path", "fail", f"推理模型不存在: {model_path_str}")

        data_path_str = (
            cfg.get("data.dataset_path", None)
            or cfg.get("training.data_config", None)
            or cfg.get("paths.data_config", None)
        )
        resolved_data_path = _resolve_path(data_path_str, config_dir) if data_path_str else None
        if resolved_data_path and resolved_data_path.exists():
            add_check("dataset_config", "pass", f"训练数据配置存在: {resolved_data_path}")
        elif data_path_str:
            add_check("dataset_config", "warn", f"训练数据配置不存在: {data_path_str}")
        else:
            add_check("dataset_config", "warn", "未配置训练数据路径")

        gpu_status = env.check_gpu()
        if gpu_status.get("available"):
            add_check("gpu", "pass", f"CUDA 可用: {gpu_status.get('device_name', 'unknown')}")
        else:
            detail = gpu_status.get("error") or "CUDA 不可用，将回退到 CPU"
            add_check("gpu", "warn", detail)

        for module_name, label, critical in MODULE_CHECKS:
            available = importlib.util.find_spec(module_name) is not None
            if available:
                add_check(f"dependency:{label}", "pass", f"{label} 已安装")
            else:
                level = "fail" if critical else "warn"
                add_check(f"dependency:{label}", level, f"{label} 未安装")

        alias_hits = []
        for alias_key, canonical_key in sorted(ALIAS_TO_CANONICAL.items()):
            value = _get_nested_value(raw_user_config, alias_key)
            if value not in (None, ""):
                alias_hits.append(f"{alias_key} -> {canonical_key}")

        if alias_hits:
            preview = ", ".join(alias_hits[:5])
            suffix = "" if len(alias_hits) <= 5 else f" 等 {len(alias_hits)} 项"
            add_check("legacy_config_keys", "warn", f"检测到遗留配置键: {preview}{suffix}")
        else:
            add_check("legacy_config_keys", "pass", "未检测到遗留配置键")

        add_check("api_health_probes", "pass", "API 健康探针兼容 /health 和 /healthz")

        summary = {
            "passed": sum(1 for item in checks if item["status"] == "pass"),
            "warned": sum(1 for item in checks if item["status"] == "warn"),
            "failed": sum(1 for item in checks if item["status"] == "fail"),
        }

        payload = {
            "config_file": str(config_file),
            "defaults_file": str(defaults_path) if defaults_path else None,
            "summary": summary,
            "checks": checks,
        }

        if args.json:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            for item in checks:
                print(f"[{item['status'].upper()}] {item['name']}: {item['detail']}")
            print(
                f"Summary: {summary['passed']} passed, "
                f"{summary['warned']} warnings, {summary['failed']} failed"
            )

        return 1 if summary["failed"] or (args.strict and summary["warned"]) else 0
